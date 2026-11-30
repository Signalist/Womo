"""Independent estimator-coordinate swap for attributing the sustained-forecast difference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from world import *
from observer import *
from branches import mse
from stats import interval

def run(system):
    ids=np.arange(87000,87128)
    x,a,g,mask,eps,_,_=map(np.stack,zip(*[parameters(int(i),system,128,'fixed') for i in ids]))
    phys=Physics(system)
    cfg=json.load(open('configs/selected.json'))[system]['joint']
    observers=[Filter(phys,len(ids),'joint',**cfg) for _ in range(2)]
    for t in range(16):
        y=x[:,0,::4]+eps[:,t]
        for v,o in enumerate(observers):
            m=mask[:,v,t]
            o.update(np.where(m,y,0),m,None if t==0 else a[:,t-1])
        if t<15:x=advance(x,a[:,t],g[:,0],system,12)
    losses=np.zeros((2,2,len(ids)))
    hidden=~mask[:,0,:16].any(1)
    for sign in (-1,1):
        act=np.full(len(ids),.8*sign)
        truth=x.copy()
        for _ in range(16):truth=advance(truth,act,g[:,0],system,12)
        for v in range(2):
            for w in range(2):
                z=observers[v].x.copy()
                z[:,-1]=observers[w].x[:,-1]
                for _ in range(16):z=phys.step(z,act)
                err=z[:,:-1].reshape(len(ids),-1,N)-truth[...,::4]
                losses[v,w]+=.5*mse(err,hidden)
    gain=(losses[:,1]-losses[:,0]).mean(0)
    state=(losses[1]-losses[0]).mean(0)
    assert np.allclose(gain+state,losses[1,1]-losses[0,0])
    return pd.DataFrame(dict(system=system,id=ids,state=state,gain=gain,total=state+gain,LL=losses[0,0],LC=losses[0,1],CL=losses[1,0],CC=losses[1,1]))
if __name__=='__main__':
    df=pd.concat([run(s) for s in SYSTEMS])
    df.to_csv('results/swap.csv',index=False)
    print([(s,k,interval(g[k].to_numpy()[None],g.id.to_numpy())) for s,g in df.groupby('system') for k in ('gain','state','total')])
