import json
from time import perf_counter
from pathlib import Path
import numpy as np
from validation import Validator
from propose import problem,proposals
from physical import task
from qualify import risk,field,coercivity
from multigoal import operator,panel_query,independent_opt

rows=[]
for seed in range(86000,86032):
    family=['iid','clamp','localized','load'][seed%4]
    c,s,_=problem(12,seed,family,count=96)
    c.lam=coercivity(c)
    ref=proposals(seed,family,'galerkin',12,[12],count=96)[0]['rho']
    v=Validator(12,s)
    rng=np.random.default_rng(seed+170000)
    anchor=1e-9+(1-1e-9)*ref**3
    goals=[]
    for g in range(8):
        # Convex mixing of equal-volume feasible physical density fields.
        rho=(1-.025*(g%3))*ref+.025*(g%3)*np.roll(ref,1+int(rng.integers(0,11)))
        Z=task(seed*16+g,1+g%2)
        k=[1,4,8][g%3]
        t=perf_counter()
        jj=v.band_values(rho,c.maps,Z)
        audit=perf_counter()-t
        target=risk(jj,k)*[1.01,.99,1.05,.95][g%4]
        goals.append((rho,Z,k,jj,target,audit))
    for name,rule,multi in [('operator','width',True),('operator_upper','upper',True),
                            ('scalar','width',False),('static','static',False)]:
        bank=[]
        t=perf_counter()
        if multi:
            bank=[operator(c,anchor)]
        preload=perf_counter()-t
        for g,(rho,Z,k,jj,target,audit) in enumerate(goals):
            c.Z=Z
            c.force=c.sys.ports@Z
            t=perf_counter()
            n0,r0=c.solves,c.rhs
            if not multi:
                bank=[field(c,anchor)]
            yes,seen,(a,b),lo,hi,bank=panel_query(c,rho,Z,k,target,bank,rule,multi)
            sec=perf_counter()-t
            oracle=independent_opt(a,b,jj,k,target)
            assert yes==(risk(jj,k)<=target) and np.max(lo/jj-1)<1e-6 and np.max(1-hi/jj)<1e-6
            if name=='static':
                assert len(seen)>=oracle
            # Consecutively acquired states at the SAME design; external
            # history can only tighten intervals. Compare all unordered pairs.
            sep=None
            if len(seen)>=2:
                loga=np.log(c.maps[seen])
                sep=float(min(np.ptp(loga[j]-loga[i]) for j in range(len(seen)) for i in range(j)))
            gamma=max(target/risk(jj,k),risk(jj,k)/target)
            needed=float(2*np.arcsinh(np.sqrt(gamma-1)))
            if rule=='width' and sep is not None:
                assert sep+1e-5>=needed,(seed,g,sep,needed)
            rows.append(dict(seed=seed,g=g,method=name,k=k,margin=target/risk(jj,k)-1,
                             yes=yes,solves=c.solves-n0+(g==0 and multi),rhs=c.rhs-r0+4*(g==0 and multi),
                             seen=len(seen),seconds=sec+(preload if g==0 else 0),point_opt=oracle,
                             separation=sep,required=needed,audit=audit))
    print(seed,flush=True)
    Path('equilibrium/results/panel.json').write_text(json.dumps(rows))
