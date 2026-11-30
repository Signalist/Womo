"""Reconstruct archived first-field boxes and find pivotal product-box coordinates."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from blocks import pivotal_count
from fixed import HERE
from propose import problem,proposals
from qualify import coercivity,field,intervals,risk


def run(folder):
    old=json.loads((HERE.parent/'refinement'/'test_states.json').read_text())
    out=[]
    for r in old:
        started,cpu=perf_counter(),process_time()
        seed,fam,k,target=r['seed'],r['family'],r['k'],r['target']
        c,_,_=problem(12,seed,fam)
        c.lam=coercivity(c)
        design=proposals(seed,fam,'galerkin',16,[16])[0]
        base=1e-9+(1-1e-9)*design['rho']**3
        y=c.maps*base
        inv=1/y
        lo,hi=intervals(field(c,base),y,inv,np.sqrt(inv.max(1)/c.lam),'transport')
        prev=r['checks']['field_width']
        assert np.isclose(risk(lo,k),prev['initial_lower']) and np.isclose(risk(hi,k),prev['initial_upper'])
        vals=np.array(r['values'])
        assert np.all(lo<=vals) and np.all(vals<=hi)
        lower=pivotal_count(lo,hi,k,target)
        assert lower<=prev['unconditional']
        if k==1:
            assert lower==prev['unconditional']
        out.append(dict(seed=seed,k=k,budget=prev['unconditional'],pivotal=lower,actual=prev['extra'],
                        lo=lo.tolist(),hi=hi.tolist(),target=target,factors=c.solves+design['coarse'],
                        cpu=process_time()-cpu,elapsed=perf_counter()-started))
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'boxes.json').write_text(json.dumps(out,allow_nan=False))
    print('PASS: reconstructed all 128 starting boxes; each pivotal count bounded by published budget.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=HERE)
    run(parser.parse_args().output)
