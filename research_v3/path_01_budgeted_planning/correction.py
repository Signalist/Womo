"""Independent single-revision engineering replication, controlled deadline and a local numerical Gauss–Newton reference."""
import json,time
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
from common import *
cal=json.loads((p1/'calibration.json').read_text());weights=dict(np.load(p1/'weights.npz'))
def select(u,t,hold,fs,m,seed,j,warm):
    tic=time.perf_counter();c=cal[str(hold)];end=tic+c['soft_seconds'][1];h=len(t)
    best=warm.copy();nlo=nhi=late=0;fallback=1
    center=classical(u,t,'burgers',hold,1)
    if time.perf_counter()<=end:best=center.copy();fallback=0
    if m=='gn' and time.perf_counter()<end:
        # Signed one-sided perturbation directed into the action box. Fit a local full-field Jacobian.
        a=np.broadcast_to(center,(1+2*h,h,2)).copy();eps=np.where(center.ravel()>0,-.015,.015)
        a[1:]+=np.diag(eps).reshape(-1,h,2)
        y=rollout(u,a,'burgers',hold,'numeric');nhi+=len(a)
        if time.perf_counter()<end:
            scale=np.full(h,dt*hold);scale[-1]+=1.;scale=np.sqrt(scale/n)[:,None]
            jac=((y[1:]-y[:1])*scale).reshape(2*h,-1).T/eps
            reg=np.sqrt(.002*dt*hold);A=np.vstack([jac,reg*np.eye(2*h)])
            b=np.r_[((t-y[0])*scale).ravel(),-center.ravel()*reg]
            shift=lsq_linear(A,b,bounds=(-1-center.ravel(),1-center.ravel())).x.reshape(h,2)
            probes=np.clip(center+np.array([.5,1.])[:,None,None]*shift,-1,1)
            v=cost(rollout(u,probes,'burgers',hold,'numeric'),probes,t,hold);nhi+=2
            if time.perf_counter()<=end:
                if v.min()<cost(y[:1],a[:1],t,hold)[0]:best=probes[v.argmin()].copy()
            else:late+=2
        else:late+=len(a)
    elif m in ('exact_local','topk') and time.perf_counter()<end:
        g=stream(seed,800+j);rates=c['per_candidate_seconds'];available=c['unit_budgets'][1]-rates['mpc']
        N=max(1,min(256,int(available/rates['exact']))) if m=='exact_local' else max(8,min(256,int((available-8*rates['exact'])/rates['cheap'])))
        acts=np.clip(center+.25*g.normal(size=(N,h,2)),-1,1);acts[0]=center
        ids=np.arange(N)
        if m=='topk':
            v=cost(rollout(u,acts,'burgers',hold,'direct',fs,weights[str(fs)]),acts,t,hold);nlo=N
            ids=np.r_[0,[i for i in np.argsort(v) if i!=0][:7]]
        base_score=np.inf
        for i in range(0,len(ids),2):
            if time.perf_counter()+.85*2*rates['exact']*h/3>=end:break
            ix=ids[i:i+2];v=cost(rollout(u,acts[ix],'burgers',hold,'numeric'),acts[ix],t,hold);nhi+=len(ix)
            if time.perf_counter()>end:late+=len(ix);break
            if v.min()<base_score:base_score=float(v.min());best=acts[ix[v.argmin()]].copy()
    ms=(time.perf_counter()-tic)*1000
    return best,dict(ms=ms,over=int(ms>c['soft_seconds'][1]*1000),late=late,fallback=fallback,exact=nhi,cheap=nlo)
def episode(seed,hold,fs,m):
    u,t,_=goal(seed,'burgers',hold);ys=[];ac=[];steps=[];warm=np.zeros((3,2))
    for j in range(6):
        target=t[j:j+3];b,s=select(u,target,hold,fs,m,seed,j,warm[:len(target)]);warm.fill(0);warm[:len(b)-1]=b[1:]
        steps.append(s);u=numeric(u[None],b[:1],'burgers',hold)[0];ys.append(u);ac.append(b[0])
    return dict(seed=seed,hold=hold,fs=fs,method=m,steps=steps,actions=np.array(ac).tolist(),**summarize_episode(np.array(ys),np.array(ac),t,hold,1))
if __name__=='__main__':
    for h in (1,3):
        for m in ('mpc','gn','exact_local','topk'):episode(811001,h,927,m)
    with open('correction.jsonl','x') as f:
        for s in range(956000,956020):
         for hold in (1,3):
          for m in np.roll(['mpc','gn','exact_local','topk'],s%4):
           for fs in ([927,1631,2749] if m=='topk' else [927]):
            f.write(json.dumps(episode(s,hold,fs,str(m)))+'\n')
    print('20 independent goals, same high soft deadline, classical proposals, no new training.')
