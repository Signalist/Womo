"""Compare research instrumentation, production and frozen development transcripts."""
import json
from pathlib import Path
import numpy as np
from judge import DecisionJudge
from propose import problem,proposals
from qualify import coercivity

here=Path(__file__).resolve().parent
total=0
for row in json.loads((here/'dev_states.json').read_text()):
    seed,fam,k,tau=row['seed'],row['family'],row['k'],row['target']
    cat,_,_=problem(12,seed,fam)
    cat.lam=coercivity(cat)
    item=proposals(seed,fam,'galerkin',16,[16])[0]
    rho=item['rho']
    for m in ('field_plan','field_width'):
        outputs=[DecisionJudge(m,diagnostics=d).check(cat,rho,k,tau,cold_nominal=True) for d in (True,False)]
        full,fast=outputs
        assert full[0]==fast[0]==row['checks'][m]['yes']
        assert np.array_equal(full[1],fast[1]) and np.array_equal(full[2],fast[2])
        assert full[3]['queried']==fast[3]==row['checks'][m]['queried']
    total+=cat.solves+item['coarse']
# At equality, independently rounded work in a box can remain ambiguous.
# Every member is the nominal material; a conservative return is essential.
cat.maps[:] = 1.
n0=cat.solves
base=1e-9+(1-1e-9)*rho**3
work=float(np.sum(cat.force*cat.displacement(base)))
for m in ('field_plan','field_width'):
    result=DecisionJudge(m).check(cat,rho,k,work,cold_nominal=True)
    assert result[0] is None and result[3]['extra']<=result[3]['unconditional']
total+=cat.solves-n0
print('PASS: identical bounds, decisions and paid queries on 16 comparisons; two ties remained unresolved.',total,'factors.')
