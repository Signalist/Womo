import argparse
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from common import HERE,REGIMES,RATE,setup,checked,run_rows
from select_record import CataloguePlan
from service import Wire,ServiceJudge,choose
from majorize import MajorPolicy
from qualify import coercivity,risk
from validation import Validator


def experiment(seed,index,dev=False):
    started,cpu=perf_counter(),process_time()
    fam=('iid','clamp','localized','load')[index%4]
    k=(1,6)[index//4%2]
    regime=REGIMES[index//8%4] if not dev else REGIMES[index%4]
    delta=(-.01,.01,-.05,.05)[(index//32+index%4+index//8)%4]
    cat,s,_=setup(12,seed,fam,regime)
    plan=CataloguePlan(cat.maps,12)
    curve={str(v):plan.tolerance(v).count for v in (0.,.05,.1,.25,.5)}
    cc,_,_=setup(12,seed,fam,regime)
    cat.lam=coercivity(cat)
    p=MajorPolicy('galerkin',1 if k==1 else 3)
    x=np.full(cat.n,.43)
    for _ in range(16):
        _,ids,_,nx,_=p.run(cc,x)
        rho=cc.modulus(x)[0]
        x=nx
    proposer=cc.solves
    order=np.r_[ids,np.setdiff1d(np.arange(48),ids)]
    values=Validator(12,s).band_values(rho,cat.maps,cat.Z)
    truth=risk(values,k)
    target=truth*(1+delta)
    assert cat.solves==0
    checks={}
    initial={}
    methods=[(m,'reuse',np.inf,m) for m in ('full','pair','cap','tolerance')]
    methods += [('lossless','fixed',np.inf,'fixed_exact')]
    if index<32:
        methods += [(m,'fixed',r,label+'_'+m) for label,r in [('native',np.inf),('paced',RATE)]
                    for m in ('full','time','lossless')]
    for idx in np.random.default_rng(seed+190010).permutation(len(methods)):
        rule,scope,rate,key=methods[idx]
        wall=perf_counter()
        wire=Wire(rate)
        t=perf_counter()
        choice=choose(cat.maps,12,scope,rule,rate)
        planning=perf_counter()-t
        judge=ServiceJudge(choice,12,wire)
        before=cat.solves
        result=judge.check(cat,rho,k,target,order,nominal=True,diagnostic=True)
        wire.close()
        elapsed=perf_counter()-wall
        checked(result,values,truth,target)
        n=cat.solves-before
        setup_bytes=8+(len(choice.layout.codes) if choice.layout else 0)
        assert wire.bytes==setup_bytes+n*(24+8*choice.values) and wire.packets==n+1
        initial[key]=judge.last_initial
        checks[key]=dict(kind=choice.kind,values=choice.values,
            distortion=float(np.expm1(choice.layout.log_error)) if choice.layout else 0.,
            factors=n,ids=judge.last_visited,yes=bool(result[0]),bytes=wire.bytes,
            setup_bytes=setup_bytes,seconds=elapsed,planning=planning)
    l0,h0=initial['full']
    for key,row in checks.items():
        low,high=initial[key]
        ratio=max(np.max(l0/low),np.max(high/h0))
        row['nominal_inflation']=float(ratio-1)
        assert ratio <= 1+row['distortion']+1e-7
        if row['distortion']==0:
            assert row['ids']==checks['full']['ids']
    assert checks['cap']['distortion']<=checks['pair']['distortion']+1e-12
    return dict(seed=seed,family=fam,k=k,regime=regime,delta=delta,target=target,truth=truth,
                scores=values.tolist(),curve=curve,checks=checks,proposer=proposer,audit=48,
                paid=cat.solves,cpu=process_time()-cpu,wall=perf_counter()-started)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    p.add_argument('--output',type=Path,default=HERE)
    a=p.parse_args()
    run_rows(a.output/('dev_fixed.json' if a.dev else 'fixed.json'),
             96000 if a.dev else 96200,4 if a.dev else 128,lambda s,i:experiment(s,i,a.dev))
