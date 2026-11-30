import json
from time import perf_counter
from pathlib import Path
import numpy as np
from qualify import Judge,risk,coercivity
from propose import problem,proposals
from validation import Validator
rows=[]
for seed in range(74100,74112):
    family=['iid','worst','load','clamp','localized'][seed%5]
    c,s,k=problem(24,seed,family)
    c.lam=coercivity(c)
    validator=Validator(24,s)
    stream=proposals(seed,family,'galerkin',30,[5,10,16,23,30])
    ys=[]
    for state in stream:
        rho=state['rho'].reshape(12,24).repeat(2,0).repeat(2,1).ravel()
        ys.append(validator.fast_values(rho,c.maps,c.Z))
    target=risk(ys[-1],k)*1.08
    for kind in ['transport','single','ratio','direct','cold']:
        model=Judge(kind)
        for state,truth in zip(stream,ys):
            rho=state['rho'].reshape(12,24).repeat(2,0).repeat(2,1).ravel()
            start=perf_counter()
            answer,lo,hi,seen=model.check(c,rho,k,target,state['order'])
            sec=perf_counter()-start
            err=max(np.max(lo/truth-1),np.max(1-hi/truth))
            assert err<1e-6 and answer==(risk(truth,k)<=target),(seed,state['step'],kind,err)
            rows.append(dict(seed=seed,kind=kind,step=state['step'],truth=risk(truth,k),target=target,
                             accepted=answer,solves=len(seen),seconds=sec,feasible=state['connected'][0],err=err))
    Path('equilibrium/results/validate_dev.json').write_text(json.dumps(rows))
    print(seed,[(kind,sum(r['solves'] for r in rows if r['seed']==seed and r['kind']==kind)) for kind in ['transport','single','ratio','direct','cold']],flush=True)
