"""Does replanning attenuate the cost even when the gain is held fixed?"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from feedback import run_episode
from observer import Physics
from world import SYSTEMS

def batch(spec):
    system,ids=spec
    cfg=json.load(open('configs/selected.json'))[system]['joint']
    phys=Physics(system);rows=[]
    for i in ids:
        for updates in ('joint','hold_gain','open_belief'):
            block=run_episode(system,int(i),'mechanism',phys,cfg,updates,(1,16))
            rows.extend(dict(updates=updates,**r) for r in block)
    return rows

def integrator():
    rows=[]
    for m in (1,2,4,16):
        for delta in (-.25,-.1,-.001,.001,.1,.25):
            # Unit target, true gain=1+delta, controller uses unit gain.
            x=0.;h=16;k=h//m
            for j in range(m):
                action=(1-x)/(h-k*j)
                x+=k*(1+delta)*action
            e=1-x
            analytic=np.prod([1-(1+delta)/r for r in range(1,m+1)])
            assert abs(e-analytic)<1e-13
            rows.append(dict(revisions=m,delta=delta,terminal_error=e,exact=analytic,
                             linearized=-delta/m))
    return rows
if __name__=='__main__':
    ids=np.arange(106000,106384)
    with ProcessPoolExecutor(8) as e:
        rows=[r for block in e.map(batch,[(s,g) for s in SYSTEMS for g in np.array_split(ids,12)]) for r in block]
    pd.DataFrame(rows).to_csv('results/extension/feedback_mechanism.csv',index=False)
    pd.DataFrame(integrator()).to_csv('results/extension/integrator.csv',index=False)
