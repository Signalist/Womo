import json
from time import perf_counter
from pathlib import Path
import numpy as np
from validation import Validator
from propose import problem,proposals
from physical import task
from qualify import risk,coercivity
from multigoal import operator,panel_query
rows=[]
for seed in range(86000,86032):
    family=['iid','clamp','localized','load'][seed%4]
    c,s,_=problem(12,seed,family,count=96)
    c.lam=coercivity(c)
    ref=proposals(seed,family,'galerkin',12,[12],count=96)[0]['rho']
    v=Validator(12,s)
    rng=np.random.default_rng(seed+170000)
    t=perf_counter()
    anchor=operator(c,1e-9+(1-1e-9)*ref**3)
    setup=perf_counter()-t
    for g in range(8):
        rho=(1-.025*(g%3))*ref+.025*(g%3)*np.roll(ref,1+int(rng.integers(0,11)))
        Z=task(seed*16+g,1+g%2)
        k=[1,4,8][g%3]
        jj=v.band_values(rho,c.maps,Z)
        truth=risk(jj,k)
        target=truth*[1.01,.99,1.05,.95][g%4]
        n0,r0=c.solves,c.rhs
        t=perf_counter()
        yes,seen,public,lo,hi,_=panel_query(c,rho,Z,k,target,[anchor.specialize(Z)],'width',False)
        sec=perf_counter()-t+(setup if g==0 else 0)
        assert yes==(truth<=target) and max(lo/jj-1)<1e-6 and max(1-hi/jj)<1e-6
        rows.append(dict(seed=seed,g=g,method='single_anchor',solves=c.solves-n0+(g==0),rhs=c.rhs-r0+4*(g==0),
                         seconds=sec,seen=len(seen)))
Path('equilibrium/results/panel_anchor.json').write_text(json.dumps(rows))
