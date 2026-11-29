"""Shared training data and per-feature-seed matched state, response, task-projection, scalar-value fits."""
import json,time
from pathlib import Path
import numpy as np
from control_env import train_actions
from common import *
from value import value_features
cfg=json.loads((p2/'config.json').read_text())
def gram(x,y):
    x=x.reshape(-1,x.shape[-1]);return x.T@x,x.T@y.ravel(),len(x)
def ridge(blocks):
    G=sum(g/n for g,r,n in blocks);R=sum(r/n for g,r,n in blocks)
    return np.linalg.solve(G+cfg['ridge']*np.eye(len(R)),R)
def make(family,hold):
    states=[];actions=[]
    for s in range(cfg['train_first'],cfg['train_first']+cfg['train_count']):
        u=initial(stream(s,1).random(6),n);a=train_actions(s)
        path=rollout(u,a,family,hold,'numeric')
        states.append(np.concatenate([np.broadcast_to(u,(8,1,n)),path],axis=1));actions.append(a)
    return np.array(states),np.array(actions)
def fit(states,actions,family,hold,seed):
    u=states[:,:,:-1].reshape(-1,n);a=actions.reshape(-1,2)
    y=(states[:,:,1:].reshape(-1,n)-prior(u,a,family,dt*hold))/(dt*hold)
    w={};times={}
    for affine in (False,True):
        start=time.perf_counter();x=feature(u,a,affine,seed)
        # Model correction is spectrally truncated. Match this forward operator during fitting.
        x=np.fft.irfft(np.fft.rfft(x,axis=1)*mask[None,:,None],n=n,axis=1)
        factual=gram(x,y);phi=x.reshape(len(states),8,6,n,-1)[:,:,0]
        labels=y.reshape(len(states),8,6,n)[:,:,0];dx=phi[:,1:]-phi[:,:1];dy=labels[:,1:]-labels[:,:1]
        response=gram(dx,dy)
        if affine:
            w['affine']=ridge([factual,response]);times['affine']=time.perf_counter()-start;continue
        w['state']=ridge([factual]);w['paired']=ridge([factual,response]);times['base_and_pair']=time.perf_counter()-start
        tic=time.perf_counter()
        # Direction of terminal MSE for each nonzero action relative to a different observed same-start goal.
        actual=states[:,1:,1];goals=np.roll(actual,1,axis=1)
        tangent=actual-goals;tangent/=np.sqrt(np.mean(tangent*tangent,axis=-1,keepdims=True))+1e-8
        projected=gram(np.mean(dx*tangent[...,None],axis=2),np.mean(dy*tangent,axis=2))
        w['task']=ridge([factual,response,projected]);times['task_increment']=time.perf_counter()-tic
    start=time.perf_counter();vg=np.zeros((23,23));vr=np.zeros(23);vn=0
    # All value targets are recombinations of the paid trajectories. Same-start windows only.
    for ss,aa in zip(states,actions):
      for h in (1,2,3):
       for gj in range(8):
        goal=ss[gj,h]
        x,base=value_features(ss[0,0],aa[:,:h],goal,hold,seed)
        g,r,nobs=gram(x,np.mean((ss[:,h]-goal)**2,axis=1)-base)
        vg+=g;vr+=r;vn+=nobs
    w['value']=ridge([(vg,vr,vn)]);times['value']=time.perf_counter()-start
    return w,times
def main():
    times={};out={}
    for family in cfg['families']:
     for hold in cfg['holds']:
        tic=time.perf_counter();states,actions=make(family,hold)
        prefix=f'{family}_{hold}';times[prefix+'_generate_s']=time.perf_counter()-tic
        np.savez_compressed(p2/f'training_{prefix}.npz',states=states,actions=actions,group=np.arange(cfg['train_first'],cfg['train_first']+len(states)))
        for seed in cfg['features']:
            w,t=fit(states,actions,family,hold,seed)
            for m,v in w.items():out[f'{prefix}_{seed}_{m}']=v
            times[f'{prefix}_{seed}']=t
    np.savez(p2/'weights.npz',**out);save(p2/'training_cost.json',times)
if __name__=='__main__':main()
