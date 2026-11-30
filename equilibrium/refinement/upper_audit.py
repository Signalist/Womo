"""Post hoc audit of prospective budgets along the fastest stopped trajectory."""
import json
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from decision import candidates,decision
from designs import CHECKS,digest,lift
from prepare import get_constant
from propose import problem,proposals
from qualify import field,intervals

here=Path(__file__).resolve().parent
rows=[]
for rec in json.loads((here/'test_designs.json').read_text()):
    start,cpu=perf_counter(),process_time()
    seed,fam,k,tau=rec['seed'],rec['family'],rec['k'],rec['target']
    cat,_,_=problem(24,seed,fam)
    cat.lam=get_constant(cat,Path('equilibrium/results/mesh_constants.json'))
    stop=rec['checks']['transport']['step']
    stream=proposals(seed,fam,'galerkin',stop,CHECKS)
    bank=[]
    trace=[]
    for item in stream:
        ref=rec['checkpoints'][str(item['step'])]
        assert digest(item['rho'])==ref['density']
        if not ref['feasible']:
            continue
        young=cat.maps*(1e-9+(1-1e-9)*lift(item['rho'])**3)
        inv=1/young
        scale=np.sqrt(inv.max(axis=1)/cat.lam)
        pending=np.ones(len(young),bool)
        lo=np.zeros(len(young))
        hi=np.full(len(young),np.inf)
        def use(w):
            l,h=intervals(w,young,inv,scale,'transport')
            np.maximum(lo,l,out=lo)
            np.minimum(hi,h,out=hi)
        for w in bank:
            use(w)
        prep=int(decision(lo,hi,k,tau) is None)
        acquired=[]
        def query(j):
            w=field(cat,young[j])
            acquired.append(w)
            use(w)
            pending[j]=False
        if prep:
            query(item['order'][0])
        eligible=candidates(lo,hi,pending,k,tau)
        cap=int(eligible.sum())
        extra=0
        while decision(lo,hi,k,tau) is None:
            j=int(np.argmax(np.where(pending,hi,-np.inf)))
            assert eligible[j]
            query(j)
            extra+=1
        assert decision(lo,hi,k,tau)==(ref['truth']<=tau) and extra<=cap
        bank=(bank+acquired)[-6:]
        trace.append(dict(step=item['step'],prep=prep,bound=cap,extra=extra))
    assert cat.solves==rec['checks']['transport']['fine']
    rows.append(dict(seed=seed,trace=trace,coarse=stream[-1]['coarse'],fine=cat.solves,
                     seconds=perf_counter()-start,cpu=process_time()-cpu))
(here/'upper_audit.json').write_text(json.dumps(rows))
print('PASS: reproduced all 64 stopped fine-factor totals; all post-initialization upper-first queries were initially eligible.')
