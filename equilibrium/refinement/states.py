"""Paired fixed-design experiments with independent exhaustive mechanical audits."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

from judge import DecisionJudge
from propose import problem,proposals
from qualify import coercivity,risk
from validation import Validator

HERE=Path(__file__).resolve().parent


def experiment(seed, index, modes, difficult=False):
    start, cpu = perf_counter(), process_time()
    family=('iid','clamp','localized','load')[index%4]
    k=(1,6)[(index//4)%2]
    group=(index//8)%4
    delta=(-.01,.01,-.05,.05)[group]
    if difficult:
        delta=.001 if index%2 else -.001
    cat,support,_=problem(12,seed,family,count=48)
    cat.lam=coercivity(cat)
    item=proposals(seed,family,'galerkin',16,[16])[0]
    rho=item['rho']
    values=Validator(12,support).band_values(rho,cat.maps,cat.Z)
    truth=risk(values,k)
    target=truth*(1+delta)
    rng=np.random.default_rng(510000+seed)
    result={}
    for kind in rng.permutation(modes):
        judge=DecisionJudge(str(kind))
        n0=cat.solves
        yes,lo,hi,a=judge.check(cat,rho,k,target,cold_nominal=True)
        assert (yes is not None and yes == (truth<=target)) and a['factors']==cat.solves-n0
        violation=float(max(np.max(lo/values-1),np.max(1-hi/values)))
        assert violation < 2e-7 and np.all(lo<=hi)
        if not a['use_plan']:
            assert a['extra']<=a['unconditional']
        if kind=='field_plan' and abs(truth-target)>judge.relative_tolerance*target+a['solved_guard']:
            assert not a['fallback'] and a['extra']<=min(a['width_plan'],a['unconditional'])
        a.update(yes=bool(yes),violation=violation)
        result[str(kind)]=a
    return dict(seed=seed,family=family,k=k,delta=delta,target=target,truth=truth,values=values.tolist(),
                checks=result,coarse_proposer=item['coarse'],audit_factors=len(values),
                elapsed=perf_counter()-start,cpu=process_time()-cpu)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['dev','test','boundary'])
    p.add_argument('--output-dir',type=Path,default=HERE)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    first,n={'dev':(92000,8),'test':(93000,128),'boundary':(93200,16)}[args.split]
    rows=[]
    dest=args.output_dir/(args.split+'_states.json')
    if dest.exists():
        rows=json.loads(dest.read_text())
        assert [r['seed'] for r in rows]==list(range(first,first+len(rows)))
    with threadpool_limits(limits=1):
        for i in range(len(rows),n):
            # One full balanced set of 32 includes the more expensive LP control.
            modes=['field_width','field_plan','scalar_ratio']
            if i<32:
                modes+=['scalar_cone']
            rows.append(experiment(first+i,i,modes,args.split=='boundary'))
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows,allow_nan=False))
            tmp.replace(dest)
            if i%8==7:
                print(first+i,flush=True)
