"""Fresh paired observations at controlled spatial resolution."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from blocks import BlockJudge, LEVELS, Partition
from propose import problem, proposals
from qualify import coercivity, risk
from validation import Validator

HERE = Path(__file__).resolve().parent


def experiment(seed, index):
    started, cpu = perf_counter(), process_time()
    family = ('iid','clamp','localized','load')[index%4]
    k = (1,6)[(index//4)%2]
    delta = (-.01,.01,-.05,.05)[(index//8)%4]
    cat,s,_ = problem(12,seed,family)
    cat.lam = coercivity(cat)
    item = proposals(seed,family,'galerkin',16,[16])[0]
    values = Validator(12,s).band_values(item['rho'],cat.maps,cat.Z)
    truth = risk(values,k)
    target = truth*(1+delta)
    tests = {}
    intervals = {}
    for scheduler in ('prefix','upper'):
        table = {}
        for level in np.random.default_rng(seed+180000).permutation(LEVELS):
            n0 = cat.solves
            t = perf_counter()
            judge = BlockJudge(Partition(12,level))
            yes,lo,hi,ids,(a,b) = judge.check(cat,item['rho'],k,target,item['order'],
                                      nominal=True,fixed=scheduler=='prefix')
            elapsed = perf_counter()-t
            assert yes is not None and yes==(truth<=target)
            assert np.all(lo<=hi) and max(np.max(lo/values-1),np.max(1-hi/values)) < 2e-7
            assert cat.solves-n0 == 1+len(ids)
            if scheduler=='prefix':
                assert ids==item['order'][:len(ids)].tolist()
                intervals[level]=(a,b)
            else:
                assert np.array_equal(a,intervals[level][0]) and np.array_equal(b,intervals[level][1])
            table[str(level)]=dict(factors=cat.solves-n0, ids=ids, seconds=elapsed, yes=bool(yes),
                initial_lo=risk(a,k), initial_hi=risk(b,k), last_lo=risk(lo,k), last_hi=risk(hi,k))
        tests[scheduler]=table
    for small,large in zip(LEVELS[:5],LEVELS[1:6]):
        l,h = intervals[small]
        ll,hh = intervals[large]
        assert np.all(ll>=l-1e-9) and np.all(hh<=h+1e-9)
        assert tests['prefix'][large]['factors']<=tests['prefix'][small]['factors']
    return dict(seed=seed,family=family,k=k,delta=delta,target=target,truth=truth,values=values.tolist(),
                order=item['order'].tolist(),tests=tests,proposer=item['coarse'],audit=len(values),
                factors=cat.solves,cpu=process_time()-cpu,elapsed=perf_counter()-started)


def run_rows(dest, first, n, ticket):
    dest.parent.mkdir(parents=True,exist_ok=True)
    rows=json.loads(dest.read_text()) if dest.exists() else []
    assert [v['seed'] for v in rows]==list(range(first,first+len(rows)))
    for i in range(len(rows),n):
        rows.append(ticket(first+i,i))
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows,allow_nan=False))
        tmp.replace(dest)
        if i%8==7 or i==n-1:
            print(first+i,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    p.add_argument('--output',type=Path,default=HERE)
    args=p.parse_args()
    run_rows(args.output/('dev_fixed.json' if args.dev else 'fixed.json'),
             95000 if args.dev else 95100,2 if args.dev else 128,experiment)
