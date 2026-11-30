"""Exploratory recovery diagnostic with explicit right-censoring. Labels are scoring only."""
import json
import numpy as np
import pandas as pd
from evaluate import read_data
from observer import Physics,Filter
from world import *

def run(sys):
    z=read_data(sys,'confirm')
    ids=z['ids'];p=Physics(sys);cfg=json.load(open('configs/selected.json'))[sys]
    out=[]
    for layout in (0,1):
        for method in ('joint','frozen','partial','info','profile'):
            f=Filter(p,len(ids),method,**cfg[method])
            g=[]
            for t in range(STEPS):
                m=z['mask'][:,layout,t]
                f.update(z['noisy'][:,t]*m,m,None if t==0 else z['a'][:,t-1])
                g.append(f.x[:,-1].copy())
            err=np.abs(np.stack(g,1)-z['gain']-(.07 if sys=='reaction' else 0))
            for b,i in enumerate(ids):
                regime=REGIMES[i%4]
                if regime=='fixed':continue
                start=int(z['j'][b])+(16 if regime=='slow' else 0)
                end=int(z['back'][b]) if regime=='return' else STEPS
                sample=err[b,start:end]<.15
                found=np.flatnonzero(sample[:-2]&sample[1:-1]&sample[2:])
                out.append(dict(system=sys,method=method,id=i,regime=regime,layout=('locked','crossed')[layout],
                    censored=int(len(found)==0),first_sustained_dt=(DT*found[0] if len(found) else np.nan),
                    follow_up_dt=DT*(end-start),delta_g=z['gain'][b,start]-z['gain'][b,0]))
    return out
if __name__=='__main__':pd.DataFrame(run('burgers')+run('reaction')).to_csv('results/recovery.csv',index=False)
