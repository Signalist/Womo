import json
from time import perf_counter
from pathlib import Path
import numpy as np
from material import Catalogue
from majorize import MajorPolicy
from validation import Validator
from loop import connection
rows=[]
for seed in range(74000,74012):
    i=seed%4
    k=1 if i==2 else 3
    support=.75 if i==3 else 1.
    v=Validator(12,support)
    for kind in ['transport','full','working','galerkin','learn']:
        cat=Catalogue(12,seed,rank=1+(i==1),support=support)
        cat.enable_band()
        policy=MajorPolicy(kind,k)
        x=np.full(cat.n,.43)
        trace=[]
        clock=perf_counter()
        for step in range(25):
            risk,ids,amb,nx,upper=policy.run(cat,x)
            if kind in ['full','transport'] and trace:
                assert risk<=trace[-1]['upper']*(1+1e-7)
            trace.append(dict(j=risk,solves=cat.solves,seconds=perf_counter()-clock,upper=upper))
            if step<24:
                x=nx
        rho=cat.modulus(x)[0]
        truth=np.sort(v.fast_values(rho,cat.maps,cat.Z))[-k:].mean()
        rows.append(dict(kind=kind,seed=seed,truth=truth,connect=connection(rho,12,support),trace=trace))
    Path('equilibrium/results/major_dev.json').write_text(json.dumps(rows))
    print(seed,[(r['kind'],round(r['truth'],2),round(r['trace'][-1]['seconds'],3),r['connect']) for r in rows[-5:]],flush=True)
