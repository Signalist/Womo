"""Run each record choice through its own genuinely stopped design trajectory."""
import argparse
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np
from common import HERE, REGIMES, RATE, checked, run_rows, setup
from service import ServiceJudge, Wire, choose
from loop import connection
from majorize import MajorPolicy
from prepare import get_constant
from qualify import risk
from validation import Validator

sys.path.append(str(HERE.parent/'refinement'))
from designs import CHECKS, digest, lift


def candidates(cat, support, k, kind, steps, points):
    policy = MajorPolicy(kind,k)
    x = np.full(cat.n,cat.sys.volume)
    for step in range(1,steps+1):
        _, ids, _, nx, _ = policy.run(cat,x)
        if step in points:
            rho = cat.modulus(x)[0]
            valid = bool(connection(rho,12,support)[0] and rho.mean()<=.430001)
            order = np.r_[ids,np.setdiff1d(np.arange(48),ids)]
            yield step,rho,valid,order
        x = nx


def reference(seed,family,regime):
    c,s,k = setup(24,seed,family,regime)
    audit = Validator(24,s)
    refs,checks = [],{}
    coarse = 0
    for kind,steps,points in [('galerkin',65,(1,25,45,65)),('working',65,(1,25,45,65)),
                              ('galerkin',48,CHECKS)]:
        cc,_,_ = setup(12,seed,family,regime)
        for step,rho,valid,_ in candidates(cc,s,k,kind,steps,points):
            if step==1 and kind=='working':
                continue
            values = audit.band_values(lift(rho),c.maps,c.Z)
            row = dict(step=step,feasible=valid,truth=risk(values,k),values=values.tolist(),density=digest(rho))
            if steps==48:
                checks[step] = row
            else:
                refs.append(dict(kind=kind,**row))
        coarse += cc.solves
    target = 1.08*min(r['truth'] for r in refs if r['feasible'])
    return target,k,refs,checks,coarse


def deploy(seed,family,regime,rule,rate,target):
    start = perf_counter()
    c,s,k = setup(24,seed,family,regime)
    t = perf_counter()
    choice = choose(c.maps,24,'reuse',rule,rate)
    planning = perf_counter()-t
    assert c.solves==0
    wire = Wire(rate)
    judge = ServiceJudge(choice,24,wire)
    c.lam = get_constant(c,HERE.parent/'results'/'mesh_constants.json')
    cc,_,_ = setup(12,seed,family,regime)
    trace,visited = [],[]
    for step,rho,valid,order in candidates(cc,s,k,'galerkin',48,CHECKS):
        result = judge.check(c,lift(rho),k,target,order) if valid else (False,None,None)
        trace.append((step,rho,valid,result))
        visited.append(judge.last_visited.copy() if valid else [])
        if result[0]:
            break
    wire.close()
    seconds = perf_counter()-start
    setup_bytes = 8+(len(choice.layout.codes) if choice.layout else 0)
    assert wire.bytes==setup_bytes+c.solves*(24+8*choice.values) and wire.packets==c.solves+1
    yes = bool(result[0])
    row = dict(step=step,accepted=yes,seconds=seconds,capped=min(seconds,.3) if yes else .3,
               fine=c.solves,coarse=cc.solves,coarse_rhs=cc.rhs,fine_rhs=c.rhs,bytes=wire.bytes,
               planning=planning,setup_bytes=setup_bytes,kind=choice.kind,values=choice.values,
               visited=visited,distortion=float(np.expm1(choice.layout.log_error)) if choice.layout else 0.)
    return trace,row


def experiment(seed,i,dev=False):
    start,cpu = perf_counter(),process_time()
    fam = ('iid','load','clamp','localized')[(i//2)%4]+('-worst' if i%2 else '')
    regime = REGIMES[i//8%4] if not dev else ('mixed','zoned')[i%2]
    target,k,refs,checks,coarse = reference(seed,fam,regime)
    methods = [(name+'_'+rule,rule,rate) for name,rate in [('native',np.inf),('paced',RATE)]
               for rule in ('full','lossless','time')]
    methods.append(('paced_tolerance','tolerance',RATE))
    out = {}
    for j in np.random.default_rng(seed+190054).permutation(len(methods)):
        key,rule,rate = methods[j]
        trace,row = deploy(seed,fam,regime,rule,rate,target)
        for step,rho,valid,result in trace:
            ref = checks[step]
            assert valid==ref['feasible'] and digest(rho)==ref['density']
            if valid:
                checked(result,np.array(ref['values']),ref['truth'],target)
            else:
                assert not result[0]
        out[key] = row
    assert len({(r['step'],r['accepted'],r['coarse']) for r in out.values()})==1
    for row in out.values():
        if row['distortion']==0:
            assert row['visited']==out['native_full']['visited']
    return dict(seed=seed,family=fam,regime=regime,k=k,target=target,references=refs,
                checkpoints=checks,methods=out,reference_coarse=coarse,audit_fine=48*(len(refs)+len(checks)),
                cpu=process_time()-cpu,elapsed=perf_counter()-start)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    p.add_argument('--output',type=Path,default=HERE)
    a=p.parse_args()
    run_rows(a.output/('dev_stopped.json' if a.dev else 'stopped.json'),
             96004 if a.dev else 96500,1 if a.dev else 64,lambda s,i:experiment(s,i,a.dev))
