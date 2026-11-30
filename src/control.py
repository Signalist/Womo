"""Passive digital control after a matched 16-observation history. Runs one episode at a time."""
from time import perf_counter
from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd
from world import parameters, advance, forcing, grid, N, DT, SIGMA
from observer import Physics,Filter
from evaluate import Neural

def episode(sys,i,layout,mode,phys,cfg):
    x,a,g,m,e,j,back=parameters(i,sys,128)
    if mode=='gru': model=Neural(sys,'gru',11)
    else:model=Filter(phys,1,mode,**cfg[sys][mode])
    x=x[None]
    sign=np.random.default_rng([823,i]).choice([-1.,1.])
    target=np.zeros_like(x[...,::4]);target[:,0]=.55*sign*forcing(grid(N))
    candidates=np.linspace(-1,1,5)
    prev=None
    costs=[]; controls=[]; times=[]; fallbacks=0
    for t in range(31):
        start=perf_counter()
        # Switch to the same bank schedule in both arms after the prefix.
        mask=m[layout if t<16 else 0,t:t+1]
        y=(x[:,0,::4]+e[t])*mask
        model.update(y,mask,prev)
        if t<15:act=float(a[t])
        else:
            # Fixed candidate count, terminal prediction horizon, action bound and measured timeout.
            scores=[]
            for c in candidates:
                p=model.forecast(np.full((1,4),c,np.float32))[3]
                scores.append(float(np.mean((p-target)**2)+.012*c*c))
            act=float(candidates[np.argmin(scores)])
            if perf_counter()-start>.10:
                act=float(prev[0]);fallbacks+=1
        times.append(perf_counter()-start)
        prev=np.array([act])
        x=advance(x,prev,g[t:t+1],sys,12)
        costs.append(DT*(np.mean((x[...,::4]-target)**2)+.012*act**2))
        controls.append(act)
    return dict(system=sys,id=i,layout=['locked','crossed'][layout],method=mode,J=sum(costs[15:])+np.mean((x[...,::4]-target)**2),
                prefix_cost=sum(costs[:15]),energy=DT*sum(np.square(controls[15:])),timeout=fallbacks,
                mean_ms=1e3*np.mean(times[15:]),peak_ms=1e3*max(times),actions=json.dumps(controls))
def run(spec):
    sys,mode=spec
    cfg=json.load(open('configs/selected.json'))
    phys=Physics(sys)
    rows=[episode(sys,i,v,mode,phys,cfg) for i in range(61000,61064) for v in (0,1)]
    pd.DataFrame(rows).to_csv(f'runs/control/{sys}_{mode}.csv',index=False)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    Path('runs/control').mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:list(pool.map(run,[(s,m) for s in ('burgers','reaction') for m in ('frozen','joint','profile','gru')]))
