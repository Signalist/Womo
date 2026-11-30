"""Prospective transfer boundary. Each opposite-action pair shares an identical initial state."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from world import *
from observer import Filter,Physics

def spectral_step(state,a,g,system):
    n=state.shape[-1]
    k=np.fft.rfftfreq(n)*n
    keep=k<=n//3
    drive=a[:,None]*forcing(grid(n))
    def rate(x):
        hat=np.fft.rfft(x)
        lap=np.fft.irfft(-k**2*hat,n=n)
        u=x[:,0]
        if system=='burgers':
            flux=np.fft.irfft(1j*k*keep*np.fft.rfft(u*u/2),n=n)
            return (.043*lap[:,0]-flux+g[:,None]*drive)[:,None]
        v=x[:,1]
        du=.055*lap[:,0]+.42*u-.38*u**3-.7*v+g[:,None]*drive*(1+.25*u)+.07*drive
        dv=.032*lap[:,1]+.52*u-.44*v
        return np.fft.irfft(keep*np.fft.rfft(np.stack((du,dv),1)),n=n)
    dt=DT/12
    for _ in range(12):
        k1=rate(state);k2=rate(state+.5*dt*k1);k3=rate(state+.5*dt*k2);k4=rate(state+dt*k3)
        state=state+dt*(k1+2*k2+2*k3+k4)/6
    return state

def mse(err,mask):
    u=(err[:,0]**2*mask).sum(1)/mask.sum(1)
    return u if err.shape[1]==1 else (u+(err[:,1]**2).mean(1))/2

def study(system,setname,start,count):
    ids=np.arange(start,start+count)
    n=128 if setname=='branch1' else 96
    step=(lambda x,a,g,s:advance(x,a,g,s,12)) if setname=='branch1' else spectral_step
    initial,commands,gains,masks,noise,_,_=map(np.stack,zip(*[parameters(int(i),system,n,'fixed') for i in ids]))
    stride=n//N
    gain=gains[:,0]
    phys=Physics(system)
    cfg=json.load(open('configs/selected.json'))[system]['joint']
    filts=[Filter(phys,count,'joint',**cfg) for _ in range(2)]
    x=initial
    for t in range(16):
        y=x[:,0,::stride]+noise[:,t]
        for v,f in enumerate(filts):
            m=masks[:,v,t]
            f.update(np.where(m,y,0),m,None if t==0 else commands[:,t-1])
        if t<15:x=step(x,commands[:,t],gain,system)
    hidden=~masks[:,0,:16].any(1)
    rows=[]
    for form in ('sustain','alternate'):
        truth={};prediction={}
        for sign in (-1,1):
            z=x.copy()
            est=[f.x.copy() for f in filts]
            for k in range(1,25):
                action=np.full(count,sign*.8*((-1)**(k-1) if form=='alternate' else 1))
                z=step(z,action,gain,system)
                est=[phys.step(v,action) for v in est]
                if k in (4,16,24):
                    truth[sign,k]=z[...,::stride].copy()
                    prediction[sign,k]=np.stack([v[:,:-1].reshape(count,-1,N) for v in est])
        for k in (4,16,24):
            for v,layout in enumerate(('locked','crossed')):
                e1=prediction[1,k][v]-truth[1,k]
                e2=prediction[-1,k][v]-truth[-1,k]
                absolute=(mse(e1,hidden)+mse(e2,hidden))/2
                response=mse((e1-e2)/2,hidden);common=mse((e1+e2)/2,hidden)
                assert np.allclose(absolute,response+common)
                for i,tot,odd,even in zip(ids,absolute,response,common):
                    rows.append(dict(split=setname,system=system,id=i,layout=layout,command=form,h=k,absolute=tot,response=odd,common=even))
    return pd.DataFrame(rows)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    keys=[(s,k,i,128) for s in SYSTEMS for k,i in [('branch1',81000),('branch2',83000)]]
    with ProcessPoolExecutor(4) as pool:tables=list(pool.map(study,*zip(*keys)))
    pd.concat(tables).to_csv('results/branches.csv',index=False)
