from pathlib import Path
import json
import numpy as np
from material import Catalogue,exhaustive
from energy import tail
from validation import Validator

rows=[]
for seed in range(71100,71104):
    c=Catalogue(12,seed,count=24,amplitude=1.1,rank=1+seed%2,support=.75)
    x=np.random.default_rng(seed).uniform(.1,.7,size=c.n)
    v=Validator(12,.75)
    rho,_=c.modulus(x)
    val,g,a,states=exhaustive(c,x,3)
    jj=v.values(rho,c.maps,c.Z)
    truth=np.array([s.value for s in states])
    error=np.max(np.abs(jj/truth-1))
    assert error<1e-9
    for kind in ['static','transport']:
        j,d,active,mem,b=tail(c,x,3,variant=kind)
        assert not b['ambiguous'] and abs(val/j-1)<1e-11 and np.max(abs(g-d))<1e-7
        rows.append(dict(seed=seed,kind=kind,error=error,lam=c.lam,**b))
# Construct a degenerate case. All equal compliances make exact membership unresolved.
c.maps[:]=1
_,_,_,_,b=tail(c,x,3)
assert b['ambiguous'] and len(b['evaluated'])==len(c.maps)
Path('equilibrium/results/certify.json').write_text(json.dumps(dict(rows=rows,tie=b),indent=1))
print('pass',len(rows),'one exact tie',b['ambiguous'])
