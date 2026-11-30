from pathlib import Path
from time import perf_counter
import json
import numpy as np
from holdout import ROOT,POINTS,dataset,lift
from propose import problem
from loop import connection
from majorize import MajorPolicy
from qualify import Judge
from prepare import get_constant
rng=np.random.default_rng(89003)
rows=[]
for i in range(128):
    seed=82000+i
    r=json.loads((ROOT/f'{seed}.json').read_text())
    for m in rng.permutation(['transport','direct','single']):
        t=perf_counter()
        c,s,k=problem(24,seed,dataset(i))
        if m!='direct':
            c.lam=get_constant(c,Path('equilibrium/results/mesh_constants.json'))
        cc,_,_=problem(12,seed,dataset(i))
        p=MajorPolicy('galerkin',k)
        judge=Judge(m)
        x=np.full(cc.n,.43)
        for step in range(1,49):
            _,ids,_,nx,_=p.run(cc,x)
            if step in [1]+POINTS:
                rho=cc.modulus(x)[0]
                yes=False
                if connection(rho,12,s)[0] and rho.mean()<=.430001:
                    order=np.r_[ids,np.setdiff1d(np.arange(48),ids)]
                    yes,*_=judge.check(c,lift(rho),k,r['target'],order)
                expected=(r['refs'][0]['j']<=r['target'] if step==1 else
                          r['generators']['galerkin'][POINTS.index(step)]['checks']['direct']['accept'])
                assert yes==expected
                if yes:
                    break
            x=nx
        wall=perf_counter()-t
        rows.append(dict(seed=seed,method=m,step=step,accepted=bool(yes),seconds=wall,capped=min(.3,wall) if yes else .3,
                         fine=c.solves,coarse=cc.solves))
    if i%16==15:print(seed,flush=True)
Path('equilibrium/results/initial_control.json').write_text(json.dumps(rows))
