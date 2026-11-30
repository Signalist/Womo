"""Physical bulk transport and ROI decisions from native measured/simulated arrays."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.signal import periodogram
from inputs import HERE,OBSER,TRANS,CACHE,wake,wake_entries,rb_path,digest,controls


def wake_score(x):
    # A Reynolds stress estimate subtracts a time mean at every spatial point.
    u,v=x[...,0].astype(float),x[...,1].astype(float)
    u-=u.mean(0)
    v-=v.mean(0)
    def block(a):return a.reshape(len(a),4,16,4,32)
    def avg(a):return a.mean(axis=(2,4))
    a,b=block(u),block(v)
    ma,mb=avg(a),avg(b)
    center=(ma*mb).mean(0)
    da=a-ma[:,:,None,:,None]
    db=b-mb[:,:,None,:,None]
    width=(np.sqrt(avg(da*da)*avg(db*db))).mean(0)
    exact=avg(a*b).mean(0)
    return exact.ravel(),center.ravel(),width.ravel()


def raw_wake(x):
    # Alternate reduction order and identity E[uv] - E[u]E[v].
    u,v=x[...,0].astype(float),x[...,1].astype(float)
    pix=(u*v).mean(0)-u.mean(0)*v.mean(0)
    return np.array([chunk.mean() for row in np.array_split(pix,4,0) for chunk in np.array_split(row,4,1)])


def heat(field):
    w,t=field[-2:]
    weights=np.polynomial.legendre.leggauss(16)[1]/2
    # 4x4 macro-blocks, 8 horizontal sites and four Gauss nodes each.
    z=weights.reshape(4,4)
    mass=z.sum(1)
    norm=z/mass[:,None]
    def mean(x):return (x.reshape(4,8,4,4)*norm[None,None,:,:]).sum(3).mean(1)
    def total(v):return float((v*mass).sum()/4)
    wa,ta=mean(w),mean(t)
    center=total(wa*ta)
    sw=(w.reshape(4,8,4,4)-wa[:,None,:,None])**2
    st=(t.reshape(4,8,4,4)-ta[:,None,:,None])**2
    half=total(np.sqrt(mean(sw)*mean(st)))
    exact=total(mean(w*t))
    assert abs(exact-center)<=half+1e-14
    assert abs(exact-float((w*t).mean(0)@weights))<1e-14
    return exact,center,half


def range_leader(mid,rad,winner,absolute):
    lo,hi=mid-rad,mid+rad
    if absolute:
        lo,hi=np.maximum(0,np.maximum(lo,-hi)),np.maximum(abs(lo),abs(hi))
    return bool(lo[winner]>np.max(np.delete(hi,winner)))


def measured():
    out=[]
    for case in wake_entries():
        clips=[]
        for clip in case['clips']:
            x=wake(case,clip)
            score,base,bound=wake_score(x)
            np.testing.assert_allclose(score,raw_wake(x),rtol=3e-12,atol=2e-17)
            assert np.all(abs(score-base)<=bound+1e-16)
            win=int(np.argmax(abs(score)))
            approx=int(np.argmax(abs(base)))
            clips.append(dict(start=clip['start'],max_roi=win,mean_only_roi=approx,
                              certified=range_leader(base,bound,win,True),score=score.tolist(),
                              means=base.tolist(),radius=bound.tolist(),usum=clip['u']['sha256'],vsum=clip['v']['sha256']))
        last=np.abs(clips[-1]['score'])
        out.append(dict(re=case['re'],stratum=case['stratum'],dt=case['dt'],clips=clips,
                        first_on_last=float(last[clips[0]['max_roi']]/last.max())))
    return out


def convection():
    manifest={r['path']:r['sha256'] for r in csv.DictReader((TRANS/'continuation/results/raw_manifest.csv').open())}
    out=[]
    for e in range(3):
        def load(p):
            assert digest(p.read_bytes())==manifest[str(p.relative_to(TRANS))]
            return np.load(p,allow_pickle=False)
        p=rb_path(e)
        with load(p) as a:
            fields=a['fields'][:,-1]
            native=a['diag'][:,-1,1]
            wall=a['wall']
        fine=p.with_name(f'audit_{e}.npz')
        with load(fine) as a:
            audited=a['case'].astype(int)
            refined=a['diag'][:,-1,1]
        ded=p.with_name(f'dedalus_{e}_17.npz')
        with load(ded) as a:
            independent=a['diag'][-1,1]
        values=np.array([heat(f) for f in fields])
        groups=[]
        for first in range(0,len(fields),4):
            score,base,bound=values[first:first+4].T
            truth=native[first:first+4]
            win=int(np.argmax(score))
            options=[]
            for j in range(first,first+4):
                par=np.random.default_rng(2210000+1000*e+j).uniform([.006,.006,0],[.018,.018,np.pi/2])
                options.append(par.tolist())
            groups.append(dict(first=first,native=int(np.argmax(truth)),projected=win,mean_only=int(np.argmax(base)),
                               certified=range_leader(base,bound,win,False),truth=truth.tolist(),parameters=options,
                               score=score.tolist(),means=base.tolist(),radius=bound.tolist()))
        out.append(dict(env=e,groups=groups,mean_integration_s=float(wall.mean()),ref_sha256=manifest[str(p.relative_to(TRANS))],
                        refined_ids=audited.tolist(),paired_native=native[audited].tolist(),refined=refined.tolist(),
                        independent_dedalus_17=float(independent),native_17=float(native[17])))
    return out


def active_control():
    rows=[]
    for file in controls():
        vals=[]
        for seg in file['segments']:
            path=CACHE/seg['local']
            assert digest(path.read_bytes())==seg['sha256']
            v=np.memmap(path,mode='r',dtype='<f4',shape=(800,*file['shape'][1:]))[:,8:56,32:112]
            if not np.isfinite(v).all():raise ValueError('nonfinite transverse velocity')
            score=.5*np.mean(np.square(v,dtype='f8'))
            alt=sum(float((t.astype(float).ravel()@t.astype(float).ravel())) for t in v)/(2*v.size)
            np.testing.assert_allclose(score,alt,rtol=3e-14)
            subset=v.reshape(800,4,12,4,20).mean(axis=(2,4),dtype='f8')
            vals.append(dict(t0=file['t0']+seg['start']*file['dt'],duration=799*file['dt'],
                             energy=float(score),coarse_means_energy=float(.5*np.mean(subset**2))))
        rows.append(dict(re=file['re'],hz=file['frequency'],dt=file['dt'],intervals=vals))
    return rows


def peaks():
    import pyarrow as pa
    manifest=json.loads((OBSER/'configs/real_index.json').read_text())
    out=[]
    for fn in ('real-data-00028-of-00073.arrow','real-data-00044-of-00073.arrow','numerical-data-00047-of-00092.arrow'):
        p=OBSER/'data/realpde'/fn
        parts=fn.split('-',1)
        path='cylinder/hf_dataset/'+parts[0]+'/'+parts[1]
        meta=next(x for x in manifest['files'] if x['rfilename']==path)
        import hashlib
        with p.open('rb') as io:h=hashlib.file_digest(io,'sha256').hexdigest()
        assert h==meta['lfs']['sha256']
        with pa.memory_map(str(p),'r') as f:
            b=next(pa.ipc.open_stream(f))
            n,y,x=[b.column(k)[0].as_py() for k in ('shape_t','shape_h','shape_w')]
            t=np.frombuffer(b.column('t')[0].as_buffer(),'<f8')
            v=np.frombuffer(b.column('v')[0].as_buffer(),'<f4').reshape(n,y,x)
            series=v[:,3*y//8:y//2,x//2:5*x//8].mean(axis=(1,2),dtype='f8')
            dt=float(np.median(np.diff(t)))
            def peak(a):
                fr,pow=periodogram(a,fs=1/dt,window='hann',detrend='constant')
                ok=(fr>=.2)&(fr<=5)
                return float(fr[ok][np.argmax(pow[ok])])
            out.append(dict(file=fn,id=b.column('sim_id')[0].as_py(),shape=[n,y,x],dt=dt,resolution_hz=1/(n*dt),
                            hz=peak(series),halves=[peak(series[:n//2]),peak(series[n//2:])],sha256=h))
    return out


if __name__=='__main__':
    data=dict(wake=measured(),convection=convection(),peaks=peaks(),control=active_control())
    (HERE/'observations.json').write_text(json.dumps(data,allow_nan=False,indent=1)+'\n')
