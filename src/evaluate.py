"""Prequential event loop. A model gets observations and known commands only."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from world import N, STEPS, DT, REGIMES, SYSTEMS, SIGMA
from observer import Physics, Filter

class Interp:
    def __init__(self,b):
        self.last=np.zeros((b,N))
        self.known=np.zeros((b,N),bool)
    def update(self,y,mask,prev):
        self.last[mask]=y[mask]
        self.known|=mask
    def forecast(self,plan):
        out=np.stack([np.interp(np.arange(N),np.flatnonzero(m),r[m],period=N) for m,r in zip(self.known,self.last)])
        return [out[:,None]]*plan.shape[1]

class POD:
    def __init__(self,sys,b):
        with np.load(f'data/{sys}_train.npz') as z:
            x=z['x'].reshape(len(z['ids']),STEPS+1,-1).astype(float)
            a=z['a']
        self.center=x.mean((0,1))
        x-=self.center
        flat=x.reshape(-1,x.shape[-1])
        basis=np.linalg.eigh(flat.T@flat)[1][:,-(12 if sys=='burgers' else 20):]
        self.B=basis
        h=x@basis
        d=np.concatenate((h[:,:-1],a[...,None],np.ones_like(a[...,None])),2)
        self.A=np.linalg.lstsq(d.reshape(-1,d.shape[-1]),h[:,1:].reshape(-1,h.shape[-1]),rcond=None)[0]
        self.h=np.zeros((b,h.shape[-1]))
        self.p=np.tile(np.cov(h[:,0].T)[None],(b,1,1))
        delta=h[:,1:]-d@self.A
        self.q=np.cov(delta.reshape(-1,h.shape[-1]).T)+np.eye(h.shape[-1])*.0004
    def step(self,h,a):
        return h@self.A[:-2]+a[:,None]*self.A[-2]+self.A[-1]
    def update(self,y,mask,prev):
        if prev is not None:
            self.h=self.step(self.h,prev)
            self.p=self.A[:-2].T@self.p@self.A[:-2]+self.q
        ix=np.where(mask)[1].reshape(len(y),-1)
        H=self.B[ix]
        ph=self.p@H.transpose(0,2,1)
        s=H@ph+np.eye(ix.shape[1])*.001
        k=np.linalg.solve(s,ph.transpose(0,2,1)).transpose(0,2,1)
        self.h+=(k@(np.take_along_axis(y,ix,1)-self.center[ix]-(H@self.h[...,None])[...,0])[...,None])[...,0]
        self.p-=k@ph.transpose(0,2,1)
    def forecast(self,plan):
        h=self.h.copy()
        out=[]
        for a in plan.T:
            h=self.step(h,a)
            out.append((h@self.B.T+self.center).reshape(len(h),-1,N))
        return out

class Neural:
    def __init__(self,system,kind,seed):
        import torch
        from learn import Recurrent
        self.torch=torch
        torch.set_num_threads(1)
        from hip import HiddenParameterFilter
        self.net=HiddenParameterFilter(1+(system=='reaction')) if kind=='hip' else Recurrent(1+(system=='reaction'),kind)
        self.net.load_state_dict(torch.load(f'runs/{system}_{kind}_{seed}/best.pt',map_location='cpu',weights_only=True))
        self.net.eval()
        self.history=[]
    def update(self,y,m,prev):
        prev=np.zeros(len(y)) if prev is None else prev
        self.history.append(np.column_stack((y*m,m,prev)).astype('f'))
    def forecast(self,plan):
        torch=self.torch
        hist=torch.from_numpy(np.stack(self.history,1))
        # Use a single query at the last prefix. Earlier outputs are discarded.
        actions=torch.zeros(len(plan),len(self.history),4)
        actions[:,-1,:plan.shape[1]]=torch.from_numpy(plan)
        with torch.no_grad(): out=self.net(hist,actions)[:,-1].numpy()
        return [out[:,0],None,None,out[:,1]]

class Scores:
    def __init__(self,z,variant):
        self.truth=z['x']
        self.never=~z['mask'][:,variant].any(1)
        self.queue=defaultdict(list)
        self.rows=[]
    def save(self,t,h,pred,gain):
        self.queue[t+h].append((t,h,pred.copy(),gain.copy()))
    def arrive(self,t):
        # Scoring has no reference to an estimator. Truth for t appears only here.
        for origin,h,pred,g in self.queue.pop(t,[]):
            err=(pred-self.truth[:,t])**2
            u=(err[:,0]*self.never).sum(1)/self.never.sum(1)
            v=err[:,1].mean(1) if err.shape[1]==2 else np.full(len(err),np.nan)
            self.rows.append((origin,h,u,v,g))

def rollout(z,layout,model):
    scores=Scores(z,layout)
    mask=z['mask'][:,layout]
    a=z['a']
    for t in range(STEPS+1):
        scores.arrive(t)
        if t==STEPS:break
        m=mask[:,t]
        model.update(np.where(m,z['noisy'][:,t],0),m,None if t==0 else a[:,t-1])
        plan=a[:,t:t+4]
        pred=model.forecast(plan)
        gain=model.x[:,-1].copy() if hasattr(model,'x') else np.full(len(a),np.nan)
        for h in (1,4):
            if t+h<=STEPS:
                p=pred[h-1]
                if p.shape[1]==1 and z['x'].shape[2]==2:
                    p=np.concatenate((p,np.zeros_like(p)),1)
                scores.save(t,h,p,gain)
    assert not scores.queue
    return scores.rows

def summarize(z,rows,sys):
    data=[]
    for h in (1,4):
        select=[v for v in rows if v[1]==h]
        t=np.array([v[0] for v in select])
        u,v,g=(np.stack([r[k] for r in select],axis=1) for k in (2,3,4))
        truth_gain=z['gain'][:,t]+(.07 if sys=='reaction' else 0.)
        hidden=(u+v)/2 if sys=='reaction' else u
        for b,i in enumerate(z['ids']):
            regime=REGIMES[i%4]
            valid=t>=8
            after=(t>=z['j'][b])&(t<z['j'][b]+12)
            special=t%20==15
            # All subgroup definitions are evaluator-only.
            data.append(dict(id=int(i),regime=regime,h=h,u=u[b,valid].mean(),v=v[b,valid].mean(),
                 hidden=hidden[b,valid].mean(),hold=hidden[b,special].mean(),post=DT*hidden[b,after].sum(),
                 gain_mae=np.mean(abs(g[b,valid]-truth_gain[b,valid])),hold_gain=np.mean(abs(g[b,special]-truth_gain[b,special])),
                 initial_gain=abs(g[b,t==15][0]-truth_gain[b,t==15][0]),
                 initial_hold=hidden[b,t==15][0],revisit=hidden[b,t>=47].mean(),
                 variation=abs(np.diff(g[b,valid])).mean()))
    return data

def read_data(sys,split):
    with np.load(f'data/{sys}_{split}.npz') as z:return {k:z[k] for k in z.files}

def run(sys,split,method,seed,config):
    z=read_data(sys,split)
    phys=Physics(sys)
    out=[]
    for layout,name in enumerate(('locked','crossed')):
        b=len(z['a'])
        if method=='interp':m=Interp(b)
        elif method=='pod':m=POD(sys,b)
        elif method in ('coda','coda_frozen'):
            from coda import SupportFit
            m=SupportFit(sys,b,adapt=method=='coda')
        elif method in ('gru','context','hip'):m=Neural(sys,method,seed)
        else:m=Filter(phys,b,method,**config)
        tick=time.monotonic()
        rows=rollout(z,layout,m)
        seconds=time.monotonic()-tick
        for r in summarize(z,rows,sys):
            out.append(dict(system=sys,method=method,seed=seed,layout=name,seconds=seconds,clips=int(m.clips[np.searchsorted(z["ids"],r["id"])]) if hasattr(m,"clips") else 0,**r))
    df=pd.DataFrame(out)
    assert np.isfinite(df[["hidden","hold","post"]]).all().all()
    return df

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('system')
    p.add_argument('split')
    p.add_argument('method')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--config',default='')
    p.add_argument('--tag',default='')
    args=p.parse_args()
    config=json.loads(args.config) if args.config else {}
    df=run(args.system,args.split,args.method,args.seed,config)
    dest=Path('runs')/args.split
    dest.mkdir(exist_ok=True)
    df.to_csv(dest/f'{args.system}_{args.method}_{args.seed}{args.tag}.csv',index=False)
