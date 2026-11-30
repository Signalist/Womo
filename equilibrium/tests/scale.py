from time import perf_counter,process_time
from pathlib import Path
import json
import numpy as np
from qualify import Judge,coercivity,risk
from propose import proposals,problem,maps
from types import SimpleNamespace
from validation import Validator
rows=[]
lam={}
for seed in range(88000,88008):
    family='iid' if seed%4<2 else 'localized'
    k=1 if seed%2 else 6
    stream=proposals(seed,family,'galerkin',16,[16])
    coarse=stream[0]
    for ny,N in [(24,48),(24,192),(24,768),(48,192)]:
        t=perf_counter()
        c,s,_=problem(ny,seed,family,count=N)
        if family=='localized':
            # Preserve the original 48-scenario proposal indices. Each later
            # block has a fixed seed, so large catalogues strictly extend it.
            blocks=[]
            for block in range(N//48):
                proxy=SimpleNamespace(sys=c.sys,seed=seed+block*10000,maps=np.empty((48,0)))
                blocks.append(maps(proxy,'localized',1.2))
            c.maps=np.concatenate(blocks)
        setup=perf_counter()-t
        t=perf_counter()
        if ny not in lam:
            lam[ny]=coercivity(c)
        c.lam=lam[ny]
        prep=perf_counter()-t
        rho=coarse['rho'].reshape(12,24).repeat(ny//12,0).repeat(ny//12,1).ravel()
        t=perf_counter()
        actual=Validator(ny,s).band_values(rho,c.maps,c.Z)
        audit=perf_counter()-t
        for sign in [-1,1]:
            tau=risk(actual,k)*(1+sign*.02)
            order=np.r_[coarse['order'][:3],np.setdiff1d(np.arange(N),coarse['order'][:3])]
            for m in ['direct','single','transport']:
                model=Judge(m)
                t=perf_counter()
                yes,lo,hi,seen=model.check(c,rho,k,tau,order)
                sec=perf_counter()-t
                assert yes==(sign==1)
                rows.append(dict(seed=seed,ny=ny,N=N,k=k,sign=sign,method=m,seconds=sec,solves=len(seen),
                                 setup=setup,prep=prep,audit=audit))
        Path('equilibrium/results/scale.json').write_text(json.dumps(rows))
    print(seed,flush=True)
