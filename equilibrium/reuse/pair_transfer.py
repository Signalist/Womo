"""Reproduce the locked Doddington single-exchange certificate transfer."""
import argparse
import gzip
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path
from time import process_time
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize

from fixed_geometry import nominal_field
from pair_rule import Record, canonical, certify
from pressure_gap import HERE, UNIT
from read_one import LIMIT
from taper import Independent, N, Plenum

TOL=F(LIMIT,UNIT)
GROUPS=(((1,),1),((2,),1),((1,2),1),((1,2),2))
SOURCE='https://ndownloader.figshare.com/files/1712709'
MD5='05dc6c1b1eb744fe2b7c040906a71fb9'


def read_volume(core='doddington',url=SOURCE,md5=MD5,member='Doddington_segmented/Dodd_4.23.raw'):
    path=HERE.parents[1]/'.cache'/core/'volume.zip'
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(url,timeout=60) as stream:
            data=stream.read(20*1024**2+1)
        assert hashlib.md5(data).hexdigest()==md5
        path.write_bytes(data)
    assert hashlib.md5(path.read_bytes()).hexdigest()==md5
    with ZipFile(path) as z:
        data=z.read(member)
    assert len(data)==575**3
    return np.frombuffer(data,dtype=np.uint8).reshape((575,)*3),hashlib.sha256(data).hexdigest()


def sections(raw):
    for i in range(16):
        z=(2*i+1)*575//32
        corner=(575-128)//2
        cut=raw[z,corner:corner+128,corner:corner+128]
        assert np.all((cut==0)|(cut==255))
        a=.7+1.8*(cut==0).reshape(N,4,N,4).mean(axis=(1,3))
        yield i,z,hashlib.sha256(cut.tobytes()).hexdigest(),a


def release(energy):
    # Sum the exact binary64 energies and normalize to a unit-mass release.
    cells=np.array([F.from_float(float(v)) for v in energy.ravel()],dtype=object).reshape(N,N)
    cells=cells/cells.sum()
    q=cells[:16,14].sum()+cells[16:24,16].sum()
    r=cells[24:,14].sum()+cells[24:,16].sum()
    cells[:16,14]=cells[16:24,16]=cells[24:,14]=cells[24:,16]=F(0)
    background=[cells[:,j].sum()+cells[:16,j-1].sum() for j in (14,16,15)]
    a,b,c=background
    return Record((a,b+q+r,c),(a+q,b+r,c+q),r)


def diagnostic(rec,tails,hinge=None):
    # Optimize direct reciprocal pressures on 65 replies, separately from tube inversion.
    t=np.linspace(0.,1.,65)
    left,right=np.asarray(rec.left,float),np.asarray(rec.right,float)
    base=(1-t[:,None])*left+t[:,None]*right
    capacity=float(rec.capacity)
    def scores(x):
        hits=base.copy()
        hits[:,0]+=x
        hits[:,1]-=x
        p=np.sort(1/(1-hits/2),axis=1)[:,::-1]
        return np.stack([p[:,:k].mean(axis=1) for k in tails])
    opt=scores(np.clip((base[:,1]-base[:,0])/2,0,capacity))
    # Independent exhaustive feasible comparison, including boundary optima.
    for w in np.linspace(0.,1.,65):
        assert np.min(scores(capacity*w)-opt)>-2e-14
    knots=[0.,1.] if hinge is None else [0.,float(hinge),1.]
    def constraints(v):
        return v[-1]-1e4*(scores(capacity*np.interp(t,knots,v[:-1]))-opt).ravel()
    fit=minimize(lambda v:v[-1],np.array([.5]*len(knots)+[10.]),method='SLSQP',
                 bounds=[(0.,1.)]*len(knots)+[(0.,None)],
                 constraints=[dict(type='ineq',fun=constraints)],
                 options=dict(ftol=1e-10,maxiter=120))
    residual=float(np.min(constraints(fit.x)))
    return dict(success=bool(fit.success),code=int(fit.status),
                feasible_upper_on_grid=float(np.max(scores(capacity*np.interp(t,knots,fit.x[:-1]))-opt)),
                residual=residual)


def inspect(rec, numeric):
    results=[]
    for tails,pieces in GROUPS:
        proof=certify(rec,tails,TOL,pieces)
        if numeric:
            hinge=None
            if pieces==2:
                internal=proof.get('knots',[])[1:-1] or rec.vertices()[1:-1] or [F(1,2)]
                hinge=internal[0]
            fit=diagnostic(rec,tails,hinge)
            if proof['status']=='pass' and fit['success']:
                assert fit['feasible_upper_on_grid']<=float(TOL)+1e-7
            proof['diagnostic']=fit
        results.append(proof)
    return results


def canonical_brackets():
    rec=canonical()
    bounds=[]
    for tails,pieces in GROUPS:
        interval={}
        for bound in (['lower','upper'] if pieces==1 else ['upper']):
            lo,hi=F(0),F(1,500)
            assert certify(rec,tails,hi,pieces)['status']=='pass'
            for _ in range(16):
                mid=(lo+hi)/2
                status=certify(rec,tails,mid,pieces)['status']
                if (status=='fail' if bound=='lower' else status!='pass'):
                    lo=mid
                else:
                    hi=mid
            interval[bound]=lo if bound=='lower' else hi
        bounds.append(interval)
    return bounds


def run(out):
    start=process_time()
    analytic=inspect(canonical(),True)
    assert [v['status'] for v in analytic]==['pass','pass','fail','pass']
    zero=Record((F(0),F(1,100),F(1,4)),(F(0),F(1,100),F(1,4)),F(1,100))
    control=inspect(zero,False)
    assert all(v['status']=='pass' for v in control)
    brackets=canonical_brackets()
    raw,sha=read_volume()
    engines={'head':Independent(N),'flow':Plenum()}
    rows=[]
    for i,z,pixel_hash,a in sections(raw):
        record=dict(index=i,z=z,sha256=pixel_hash,assemblies={})
        for name,engine in engines.items():
            p,field=nominal_field(engine,a)
            rec=release(field)
            proofs=inspect(rec,numeric=name=='flow')
            record['assemblies'][name]=dict(p=p,left=rec.left,right=rec.right,capacity=rec.capacity,
                                            knots=rec.vertices(),proofs=proofs)
        h,f=record['assemblies'].values()
        assert abs(h['p']-f['p'])<1e-9
        assert [v['status'] for v in h['proofs']]==[v['status'] for v in f['proofs']]
        rows.append(record)
        print(i,[x['status'] for x in f['proofs']],flush=True)
    elapsed=process_time()-start
    assert elapsed<=240
    data=dict(sha256=sha,threshold=TOL,canonical=analytic,canonical_bounds=brackets,
              control=control,rows=rows,cpu=elapsed,nominal_solves=32,grid_programs=68)
    out.write_bytes(gzip.compress(json.dumps(data,default=str,separators=(',',':')).encode(),mtime=0))
    print(brackets,elapsed)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'pair-transfer.json.gz')
    run(p.parse_args().out)
