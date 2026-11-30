"""Numerical, causal and analytic regression checks using development IDs only."""
from scipy.integrate import solve_ivp
import numpy as np
import json
from world import *
from observer import Physics, Filter, local_gain

def solvers(s):
    ids=np.arange(30000,30008)
    states=[generate(s,ids,n,k)['x'].astype(float) for n,k in [(32,4),(64,4),(128,12),(256,48)]]
    errors=[np.sqrt(np.mean((x-states[-1])**2)) for x in states[:-1]]
    temporal=np.sqrt(np.mean((generate(s,ids,64,8)['x']-states[1])**2))
    z,a,g,*_=parameters(30001,s,64)
    flat=lambda t,y:rhs(y.reshape(1,*z.shape),a[:1],g[:1],s).ravel()
    ref=solve_ivp(flat,(0,DT),z.ravel(),rtol=1e-11,atol=1e-12,method='DOP853')
    err=np.max(np.abs(ref.y[:,-1].reshape(z.shape)-advance(z[None],a[:1],g[:1],s,8)[0]))
    # Central periodic Burgers mass balance with zero-mean forcing.
    mass=None
    if s=="burgers":
        full=z[None].copy()
        mean=full.mean()
        drift=[]
        for act,force in zip(a,g):
            full=advance(full,np.array([act]),np.array([force]),s,8)
            drift.append(abs(full.mean()-mean))
        mass=max(drift)
        assert mass<1e-12
    print(s,errors,temporal,err,flush=True)
    assert errors[2]<errors[1]<errors[0] and temporal<errors[1] and err<1e-4
    p=Physics(s)
    x=np.array([np.r_[states[0][0,0].ravel(),p.prior]])
    direction=np.random.default_rng(92).normal(size=x.shape)
    h=1e-6
    num=(p.step(x+h*direction,a[:1])-p.step(x-h*direction,a[:1]))/(2*h)
    jacerr=abs(num-(p.step(x,a[:1],True)[1]@direction[...,None])[...,0]).max()
    assert jacerr<1e-7
    return dict(rms_vs_grid256=errors,time_refine64=temporal,dop853_step_linf=err,mean_drift=mass,jac_linf=jacerr)

def geometry():
    # H observes one of two independent offsets; a square forcing has a binary primitive.
    t=np.arange(16)
    phase=t%2
    out={}
    rng=np.random.default_rng(53)
    for key,bank in dict(locked=phase,crossed=((t+1)//2)%2).items():
        H=np.eye(2)[bank]
        X=np.column_stack([H,phase])
        r=phase-H@np.linalg.lstsq(H,phase,rcond=None)[0]
        P=np.diag([2.,2.,.43**2])
        sigma=.05
        cov=np.linalg.inv(np.linalg.inv(P)+X.T@X/sigma**2)
        y=X@np.array([.2,-.4,1.3])+rng.normal(0,sigma,len(t))
        batch=cov@(X.T@y/sigma**2)
        mean=np.zeros(3)
        for row,v in zip(X,y):
            gain=P@row/(row@P@row+sigma**2)
            mean+=gain*(v-row@mean)
            P-=np.outer(gain,row@P)
        assert np.allclose(batch,mean) and np.allclose(cov,P)
        out[key]=dict(likelihood_info=float(r@r/sigma**2),posterior_gain_sd=float(np.sqrt(cov[-1,-1])),
                      augmented_rank=int(np.linalg.matrix_rank(X)),kf_batch_delta=float(abs(batch-mean).max()))
    assert out['locked']['likelihood_info']<1e-20 and out['crossed']['likelihood_info']>100
    return out

if __name__=='__main__':
    report={s:solvers(s) for s in SYSTEMS}
    report['geometry']=geometry()
    Path('results/checks.json').write_text(json.dumps(report,indent=2))
    print(report)
