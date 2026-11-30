"""Executed finite-horizon control with a randomized history and fixed action-revision intervals."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from branches import spectral_step
from observer import Filter, Physics
from world import DT, N, advance, forcing, grid, parameters

DECISIONS = 16
CANDIDATES = np.linspace(-1.,1.,17)
ENERGY_WEIGHT = .012
DEADLINE = .10
SPLITS = {'pilot':(100000,48),'test':(102000,768),'confirm':(104000,768)}

def plan(phys,estimate,target,remaining):
    states=np.repeat(estimate,len(CANDIDATES),axis=0)
    cost=np.zeros(len(CANDIDATES))
    for _ in range(remaining):
        states=phys.step(states,CANDIDATES)
        loss=((states[:,:-1]-target.ravel())**2).mean(axis=1)
        cost+=DT*(loss+ENERGY_WEIGHT*CANDIDATES**2)
    return float(CANDIDATES[np.argmin(cost+loss)])

def plant_step(x,a,g,system,spectral):
    if spectral:
        return spectral_step(x,a,g,system)
    return advance(x,a,g,system,12)

def run_episode(system,i,split,phys,cfg,updates="joint",intervals=(1,4,8,16)):
    spectral=split in ('confirm','mechanism')
    n=96 if spectral else 128
    x,commands,g,masks,noise,_,_=parameters(i,system,n,'fixed')
    stride=n//N
    actual=x[None]
    gain=g[:1]
    # Exact same physical prefix in both arms; only readout indices differ.
    readings=[]
    for t in range(16):
        readings.append(actual[:,0,::stride].copy()+noise[t])
        if t<15:actual=plant_step(actual,commands[t:t+1],gain,system,spectral)
    direction=np.random.default_rng([613,i]).choice([-1.,1.])
    target=np.zeros_like(actual[...,::stride])
    target[:,0]=direction*.55*forcing(grid(N))
    # On confirmation, align first and final bank as an extra control.
    crossed=(np.arange(16)//2)%2 if spectral else ((np.arange(16)+1)//2)%2
    records=[]
    for name,banks in [('locked',np.arange(16)%2),('crossed',crossed)]:
        for interval in intervals:
            filt=Filter(phys,1,'joint',**cfg)
            for t,bank in enumerate(banks):
                prefix_start=perf_counter()
                mask=masks[0,bank:bank+1]
                filt.update(np.where(mask,readings[t],0),mask,commands[t-1:t] if t else None)
            last_update_s=perf_counter()-prefix_start
            theta=float(filt.x[0,-1])
            if updates=="hold_gain":
                filt.method="partial"
                filt.beta=0.
            roll=actual.copy()
            actions=[];elapsed=[];timeouts=0;stage=0.
            act=float(commands[14])
            for k in range(DECISIONS):
                start=perf_counter()-(last_update_s if k==0 else 0.)
                if k:
                    mask=masks[0,15+k:16+k]
                    y=roll[:,0,::stride]+noise[15+k]
                    if updates=="open_belief":
                        filt.x=phys.step(filt.x,np.array([act]))
                    else:
                        filt.update(np.where(mask,y,0),mask,np.array([act]))
                if k%interval==0:
                    proposal=plan(phys,filt.x,target,DECISIONS-k)
                    if perf_counter()-start>DEADLINE:timeouts+=1
                    else:act=proposal
                elapsed.append(perf_counter()-start)
                actions.append(float(act))
                roll=plant_step(roll,np.array([act]),gain,system,spectral)
                error=float(((roll[...,::stride]-target)**2).mean())
                stage+=DT*(error+ENERGY_WEIGHT*act**2)
            records.append(dict(system=system,split=split,id=i,layout=name,interval=interval,
                         J=stage+error,stage=stage,terminal=error,energy=DT*np.dot(actions,actions),
                         first=actions[0],gain_est=theta,mean_ms=1000*np.mean(elapsed),
                         peak_ms=1000*max(elapsed),timeouts=timeouts,actions=json.dumps(actions)))
            if updates!="joint":
                assert abs(filt.x[0,-1]-theta)<1e-12
    return records

def group(job):
    s,split,ids=job
    phys=Physics(s)
    cfg=json.load(open('configs/selected.json'))[s]['joint']
    return [r for i in ids for r in run_episode(s,int(i),split,phys,cfg)]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=SPLITS)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    start,n=SPLITS[args.split]
    tasks=[(s,args.split,ids) for s in ('burgers','reaction') for ids in np.array_split(np.arange(start,start+n),12)]
    with ProcessPoolExecutor(args.workers) as pool:
        records=[r for group_rows in pool.map(group,tasks) for r in group_rows]
    df=pd.DataFrame(records)
    assert np.isfinite(df.J).all() and len(df)==n*16
    dest=Path(f'results/extension/feedback_{args.split}.csv')
    df.to_csv(dest,index=False)
    print(df.groupby(['system','interval','layout']).J.mean().unstack())
    print('timeouts',df.timeouts.sum(),flush=True)
if __name__=='__main__':main()
