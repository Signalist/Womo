import json,resource
from pathlib import Path
from time import perf_counter
import numpy as np
from holdout import ROOT,dataset,lift,POINTS
from propose import problem
from majorize import MajorPolicy
from loop import connection
from qualify import Judge,coercivity,risk
from validation import Validator
from pcg import pcg_check
rows=[]
for i in range(32):
    seed=82000+i
    data=json.loads((ROOT/f'{seed}.json').read_text())
    family=dataset(i)
    for kind in ['direct','transport','single','pcg']:
        begin=perf_counter()
        c,s,k=problem(24,seed,family)
        create=perf_counter()-begin
        start=perf_counter()
        c.lam=coercivity(c) if kind!='direct' else 0.
        offline=perf_counter()-start
        cat,_,_=problem(12,seed,family)
        p=MajorPolicy('galerkin',k)
        judge=Judge(kind)
        x=np.full(cat.n,.43)
        fine=0
        tri=0
        accepted=False
        for step in range(1,49):
            val,ids,amb,nx,upper=p.run(cat,x)
            if step in POINTS:
                rho=cat.modulus(x)[0]
                order=np.r_[ids,np.setdiff1d(np.arange(len(cat.maps)),ids)]
                if connection(rho,12,s)[0] and rho.mean()<=.430001:
                    if kind=='pcg':
                        accepted,n,t=pcg_check(c,lift(rho),k,data['target'],order)
                        fine+=n
                        tri+=t*c.force.shape[1]
                    else:
                        accepted,lo,hi,seen=judge.check(c,lift(rho),k,data['target'],order)
                        fine+=len(seen)
                truth=data['generators']['galerkin'][POINTS.index(step)]
                assert accepted==truth['checks']['direct']['accept'],(seed,step,kind)
                if accepted:
                    break
            x=nx
        elapsed=perf_counter()-begin
        start=perf_counter()
        v=Validator(24,s)
        rv=risk(v.band_values(lift(rho),c.maps,c.Z),k)
        audit=perf_counter()-start
        assert abs(rv/truth['truth']-1)<1e-7
        rows.append(dict(seed=seed,kind=kind,step=step,success=bool(accepted),fine=fine,coarse=cat.solves,
                         seconds=elapsed,setup=create,preparation=offline,marginal=elapsed-offline,
                         reference_audit=audit,tri_rhs=tri,risk=rv))
    print(seed,flush=True)
    Path('equilibrium/results/replay.json').write_text(json.dumps(rows))
