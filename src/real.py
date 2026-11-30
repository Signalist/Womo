"""Complete-trajectory, unaligned cylinder transfer. Time axes stay independent."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

GY,GX=12,24
y_axis=np.linspace(.015,.168,GY)
x_axis=np.linspace(.015,.314,GX)
Y,X=np.meshgrid(y_axis,x_axis,indexing='ij')
sites=np.column_stack((Y.ravel(),X.ravel()))
D=GY*GX

def read(path):
    with pa.memory_map(str(path),'r') as f:
        reader=pa.ipc.open_stream(f)
        record=next(reader)
        assert next(reader,None) is None and record.num_rows==1
        n,h,w=[record.column(k)[0].as_py() for k in ('shape_t','shape_h','shape_w')]
        def array(k,type):return np.frombuffer(record.column(k)[0].as_buffer(),dtype=type)
        x,y=[array(k,'<f8').reshape(h,w) for k in ('x','y')]
        t=array('t','<f8')
        assert np.allclose(x,x[0:1]) and np.allclose(y,y[:,0:1]) and np.all(np.diff(t)>0)
        values=[]
        for k in ('u','v'):
            # Only actual real velocity observations are scored. No pressure data enter.
            v=array(k,'<f4').reshape(n,h,w)[::8]
            interp=RegularGridInterpolator((y[:,0],x[0]),v.transpose(1,2,0))
            values.append(interp(sites).T)
        out=np.stack(values,1).reshape(-1,2*D)
        name=record.column('sim_id')[0].as_py()
        meta=dict(name=name,raw_shape=[n,h,w],t_range=[t[0],t[-1]],dt=float(np.median(np.diff(t))),
                  x_range=[x.min(),x.max()],y_range=[y.min(),y.max()],velocity_dtype='little-endian float32',
                  coords_dtype='little-endian float64',scored_grid=[GY,GX],sample_stride=8,
                  target='u,v on common interior coordinates via bilinear interpolation')
        assert np.isfinite(out).all()
        return name,out,meta

def fit(tracks):
    stack=np.concatenate(tracks)
    mean=stack.mean(0)
    vals,b=np.linalg.eigh((stack-mean).T@(stack-mean))
    B=b[:,-24:]
    projected=[(x-mean)@B for x in tracks]
    x=np.concatenate([s[:-1] for s in projected]); y=np.concatenate([s[1:] for s in projected])
    A=np.linalg.solve(x.T@x+np.eye(24)*1e-4,x.T@y)
    err=y-x@A
    q=np.cov(err.T)+np.eye(24)*1e-7
    R=float(np.mean(((stack-mean)-(stack-mean)@B@B.T)**2)+1e-6)
    return mean,B,A,np.cov(x.T),q,R

def evaluate(field,condition,model):
    avg,B,A,P0,Q,R=model
    rows=[]
    for layout_seed in range(8):
        rng=np.random.default_rng(941+layout_seed)
        banks=rng.choice(D,2*18,replace=False).reshape(2,18)
        always=np.setdiff1d(np.arange(D),banks)
        hidden=np.r_[always,D+always]
        for name in ('locked','crossed'):
            h=np.zeros(B.shape[1]);P=P0.copy()
            prev=np.tile(avg.reshape(2,D),(1,1))
            seen=np.zeros(D,bool)
            queue={}
            sums={}
            for t,state in enumerate(field):
                for method,horizon,pred in queue.pop(t,[]):
                    e=((pred-state)[hidden]**2).reshape(2,-1).mean(1)
                    key=method,horizon
                    if key not in sums:sums[key]=[]
                    sums[key].append(e)
                m=banks[(t%2 if name=='locked' else ((t+1)//2)%2)]
                ix=np.r_[m,m+D]
                obs=state[ix]
                if t:
                    h=h@A;P=A.T@P@A+Q
                H=B[ix];ph=P@H.T
                K=np.linalg.solve(H@ph+np.eye(len(ix))*R,ph.T).T
                h+=K@(obs-avg[ix]-H@h)
                P-=K@ph.T
                prev[:,m]=obs.reshape(2,-1);seen[m]=True
                if t<8:continue
                near=cKDTree(sites[seen]).query(sites,k=4)
                weights=(near[0]+1e-7)**-2
                interpolated=((prev[:,seen][:,near[1]]*weights).sum(-1)/weights.sum(-1)).ravel()
                for horizon in (1,4):
                    if t+horizon>=len(field):continue
                    row=queue.setdefault(t+horizon,[])
                    pod=avg+(h@np.linalg.matrix_power(A,horizon))@B.T
                    for k,f in [('sim_mean',avg),('spatial_persistence',interpolated),('sim_pod_kf',pod)]:
                        row.append((k,horizon,f.copy()))
            assert not queue
            for (method,horizon),errs in sums.items():
                u,v=np.mean(errs,0)
                rows.append(dict(condition=condition,mask_seed=layout_seed,schedule=name,method=method,h=horizon,
                                 origins=len(errs),u_mse=u,v_mse=v,mean_mse=(u+v)/2))
    return rows

def main():
    paths=sorted(Path('data/realpde').glob('*.arrow'))
    assert len(paths)==5
    numeric=[];real={};info={}
    for path in paths:
        name,field,m=read(path)
        info[path.name]=m
        if path.name.startswith('numerical'):numeric.append(field)
        else:real[name]=field
    known={v['name'] for k,v in info.items() if k.startswith('numerical')}
    assert '4687.h5' in known and '6656.h5' not in known
    model=fit(numeric)
    rows=[]
    for name,field in real.items():
        for row in evaluate(field,name,model):rows.append(dict(training_sim_condition_seen=name in known,**row))
    Path('results/real_manifest.json').write_text(json.dumps(info,indent=2))
    pd.DataFrame(rows).to_csv('results/real.csv',index=False)
if __name__=='__main__':main()
