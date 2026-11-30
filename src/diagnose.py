"""Privileged interventions on forecast initialization at t15; held apart from deployment."""
import numpy as np
import pandas as pd
from world import *
from observer import *
from evaluate import read_data

def dissect(sys,split):
    z=read_data(sys,split)
    p=Physics(sys)
    cfg=json.load(open('configs/selected.json'))[sys]['joint']
    rows=[]
    t=15
    for layout in (0,1):
        filt=Filter(p,len(z['a']),'joint',**cfg)
        for k in range(t+1):
            m=z['mask'][:,layout,k]
            filt.update(np.where(m,z['noisy'][:,k],0),m,None if k==0 else z['a'][:,k-1])
        estimate=filt.x.copy()
        for exact_state,exact_gain in [(False,False),(True,False),(False,True),(True,True)]:
            x=estimate.copy()
            if exact_state:x[:,:-1]=z['x'][:,t].reshape(len(x),-1)
            if exact_gain:x[:,-1]=z['gain'][:,t]+(.07 if sys=='reaction' else 0)
            for act in z['a'][:,t:t+4].T:x=p.step(x,act)
            e=(x[:,:-1].reshape(len(x),-1,N)-z['x'][:,t+4])**2
            m=~z['mask'][:,layout].any(1)
            loss=(e[:,0]*m).sum(1)/m.sum(1)
            if sys=='reaction':loss=(loss+e[:,1].mean(1))/2
            for i,v in zip(z['ids'],loss):
                rows.append(dict(system=sys,split=split,id=i,layout=('locked','crossed')[layout],exact_state=exact_state,exact_gain=exact_gain,mse=v))
    return rows
if __name__=='__main__':
    pd.DataFrame([r for s in SYSTEMS for split in ('test','confirm') for r in dissect(s,split)]).to_csv('results/oracles.csv',index=False)
