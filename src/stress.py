from pathlib import Path
import json
import numpy as np
import pandas as pd
from world import *
from evaluate import rollout,summarize
from observer import Physics,Filter

def stress(system,variant):
    ids=np.arange(71000,71064)
    z=generate(system,ids,128,12,variant=='omitted')
    if variant=='endpoints':
        # AABB instead of ABBA. Preserves exactly the bank at both ends of the prefix.
        tt=np.arange(STEPS+1)
        z['mask'][:,1]=z['mask'][:,0,(tt//2)%2]
    if variant=='shuffled':
        for b,i in enumerate(ids):
            r=np.random.default_rng([8771,i])
            for t in (0,20,40):r.shuffle(z['a'][b,t:t+15])
        start=np.stack([parameters(int(i),system,128)[0] for i in ids])
        noise=z['noisy']-z['x'][:,:,0]
        for t in range(STEPS):
            start=advance(start,z['a'][:,t],z['gain'][:,t],system,12)
            z['x'][:,t+1]=start[...,::4]
        z['noisy']=z['x'][:,:,0]+noise
    phys=Physics(system)
    cfg=json.load(open('configs/selected.json'))[system]['joint']
    records=[]
    for layout,name in enumerate(('locked','crossed')):
        observer=Filter(phys,len(ids),'joint',**cfg)
        for row in summarize(z,rollout(z,layout,observer),system):
            records.append(dict(variant=variant,system=system,layout=name,**row))
    return pd.DataFrame(records)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    keys=[(s,v) for s in SYSTEMS for v in ('original','endpoints','shuffled','omitted')]
    with ProcessPoolExecutor(4) as pool:
        tables=list(pool.map(stress,*zip(*keys)))
    pd.concat(tables).to_csv('results/stress.csv',index=False)
