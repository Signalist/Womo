import json
from pathlib import Path
from time import perf_counter
import numpy as np
from material import Catalogue
from loop import optimize
from validation import Validator
rows=[]
for seed in range(74000,74012):
    i=seed%4
    k=1 if i==2 else 3
    rank=1+(i==1)
    support=.75 if i==3 else 1.
    val=Validator(12,support)
    exact=None
    for kind in ['full','transport','cold','static','history','galerkin','learn','working']:
        c=Catalogue(12,seed,rank=rank,support=support)
        trace,xx=optimize(c,k,kind,20)
        check=val.values(c.sys.mesh.H@xx[-1],c.maps,c.Z)
        j=float(np.sort(check)[-k:].mean())
        if kind=='full':
            exact=xx
        err=float(np.max(abs(xx-exact)))
        if kind in ['full','transport','cold','static','history']:
            assert err<1e-7 and abs(j/trace[-1]['value']-1)<2e-6,(seed,kind,err,j)
        rows.append(dict(kind=kind,seed=seed,k=k,j=j,design_difference=err,trace=trace))
    print(seed,[(r['kind'],round(r['trace'][-1]['seconds'],3),r['trace'][-1]['solves']) for r in rows[-8:]],flush=True)
    Path('equilibrium/results/closed_dev.json').write_text(json.dumps(rows))
