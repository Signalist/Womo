"""Actually stopped paired deployments, including an assembled-matrix competitor."""
import argparse
import sys
from time import perf_counter, process_time

import numpy as np
from fixed import HERE, run_rows
from blocks import Partition, BlockJudge
from loop import connection
from majorize import MajorPolicy
from pcg import pcg_check
from prepare import get_constant
from propose import problem, proposals
from qualify import Judge, risk
from validation import Validator

sys.path.insert(0,str(HERE.parent/'refinement'))
from designs import CHECKS, digest, lift

METHODS=('direct','single','full','1','4','16','48','pcg')


def reference(seed,family):
    c,s,k=problem(24,seed,family)
    validator=Validator(24,s)
    refs,checks=[],{}
    coarse=0
    for kind,steps,points in [('galerkin',65,(1,25,45,65)),('working',65,(1,25,45,65)),
                             ('galerkin',48,CHECKS)]:
        items=proposals(seed,family,kind,steps,points)
        coarse+=items[-1]['coarse']
        for item in items:
            st=item['step']
            if kind=='working' and st==1:
                continue
            scores=validator.band_values(lift(item['rho']),c.maps,c.Z)
            obj=dict(step=st,feasible=bool(item['connected'][0] and item['volume']<=.430001),
                     truth=risk(scores,k),values=scores.tolist(),density=digest(item['rho']))
            if steps==48:
                checks[st]=obj
            else:
                refs.append(dict(kind=kind,**obj))
    target=1.08*min(q['truth'] for q in refs if q['feasible'])
    return k,target,refs,checks,coarse


def deploy(seed,family,method,target):
    started=perf_counter()
    c,s,k=problem(24,seed,family)
    if method!='direct':
        c.lam=get_constant(c,HERE.parent/'results'/'mesh_constants.json')
    cc,_,_=problem(12,seed,family)
    policy=MajorPolicy('galerkin',k)
    if method in ('1','4','16','48') or method.startswith('half_'):
        judge=BlockJudge(Partition(24,method))
    elif method!='pcg':
        judge=Judge('transport' if method=='full' else method)
    x=np.full(cc.n,.43)
    trace=[]
    prec_factors,prec_rhs=0,0
    for step in range(1,49):
        _,ids,_,nx,_=policy.run(cc,x)
        if step in CHECKS:
            rho=cc.modulus(x)[0]
            feasible=bool(connection(rho,12,s)[0] and rho.mean()<=.430001)
            yes,lo,hi=False,None,None
            if feasible:
                order=np.r_[ids,np.setdiff1d(np.arange(48),ids)]
                if method=='pcg':
                    yes,n,tri=pcg_check(c,lift(rho),k,target,order)
                    prec_factors+=n
                    prec_rhs+=tri*c.force.shape[1]
                else:
                    yes,lo,hi,*_=judge.check(c,lift(rho),k,target,order)
            trace.append((step,rho,feasible,yes,lo,hi))
            if yes:
                break
        x=nx
    seconds=perf_counter()-started
    return trace,dict(step=step,accepted=bool(yes),seconds=seconds,capped=min(seconds,.3) if yes else .3,
                      fine=c.solves+prec_factors,coarse=cc.solves,coarse_rhs=cc.rhs,
                      direct_rhs=c.rhs,preconditioner_rhs=prec_rhs)


def experiment(seed,index,methods_to_run=METHODS):
    started,cpu=perf_counter(),process_time()
    family=('iid','load','clamp','localized')[(index//2)%4]+('-worst' if index%2 else '')
    k,target,refs,checks,coarse=reference(seed,family)
    methods={}
    for m in np.random.default_rng(seed+187000).permutation(methods_to_run):
        trace,row=deploy(seed,family,m,target)
        for st,rho,valid,yes,lo,hi in trace:
            ref=checks[st]
            assert valid==ref['feasible'] and digest(rho)==ref['density']
            assert yes is not None and yes==(valid and ref['truth']<=target),(seed,m,st)
            if lo is not None:
                scores=np.asarray(ref['values'])
                assert max(np.max(lo/scores-1),np.max(1-hi/scores))<2e-7
        row['checked']=[p[0] for p in trace]
        methods[str(m)]=row
    assert len({(q['step'],q['accepted'],q['coarse']) for q in methods.values()})==1
    return dict(seed=seed,family=family,k=k,target=target,references=refs,checkpoints=checks,
                methods=methods,reference_coarse=coarse,audit_fine=48*(len(refs)+len(checks)),
                cpu=process_time()-cpu,elapsed=perf_counter()-started)


if __name__=='__main__':
    from pathlib import Path
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--dev',action='store_true')
    modes.add_argument('--transfer',action='store_true')
    parser.add_argument('--output',type=Path,default=HERE)
    args=parser.parse_args()
    if args.transfer:
        run_rows(args.output/'transfer.json',95600,32,
                 lambda seed,i:experiment(seed,i,('1','half_x','half_y','full')))
    else:
        run_rows(args.output/('dev_stopped.json' if args.dev else 'stopped.json'),
                 95300 if args.dev else 95400,1 if args.dev else 64,experiment)
