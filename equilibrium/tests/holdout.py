"""Frozen end-to-end and exact-tail experiments; restart at the first unfinished ticket."""
import argparse,json,os,resource
from pathlib import Path
from time import perf_counter,process_time
from hashlib import sha256
import numpy as np
from propose import proposals,problem
from validation import Validator
from qualify import Judge,risk,coercivity
from physical import oc
from policies import Policy
from loop import connection

ROOT=Path('equilibrium/results/holdout')
ROOT.mkdir(exist_ok=True)
POINTS=[5,10,16,24,36,48]


def lift(rho):
    return rho.reshape(12,24).repeat(2,axis=0).repeat(2,axis=1).ravel()


def dataset(i):
    return ['iid','load','clamp','localized'][(i//2)%4]+('-worst' if i%2 else '')


def fullcheck(v,c,rho,k):
    start=perf_counter()
    jj=v.band_values(lift(rho),c.maps,c.Z)
    return jj,risk(jj,k),perf_counter()-start


def ticket(i):
    seed=82000+i
    family=dataset(i)
    begin=perf_counter()
    cpu=process_time()
    t=perf_counter()
    c,s,k=problem(24,seed,family)
    fine_setup=perf_counter()-t
    t=perf_counter()
    c.lam=coercivity(c)
    coef_time=perf_counter()-t
    val=Validator(24,s)
    refs=[]
    designs={}
    allscores={}
    refcost={'coarse':0,'fine':0,'seconds':0.}
    t=perf_counter()
    for kind in ['galerkin','working']:
        items=proposals(seed,family,kind,65,[1,25,45,65])
        refcost['coarse']+=items[-1]['coarse']
        for item in items:
            if kind=='working' and item['step']==1:
                continue
            jj,j,dt=fullcheck(val,c,item['rho'],k)
            name='ref_'+kind+str(item['step'])
            designs[name]=item['rho']
            allscores[name]=jj
            refs.append(dict(j=j,step=item['step'],kind=kind,feasible=item['connected'][0]))
            refcost['fine']+=len(jj)
    refcost['seconds']=perf_counter()-t
    best=min(r['j'] for r in refs if r['feasible'])
    target=1.08*best
    gen={}
    for kind in ['galerkin','learn','working']:
        stream=proposals(seed,family,kind,48,POINTS)
        judges={v:Judge(v) for v in ['transport','single','direct','ratio','cold']}
        rows=[]
        for item in stream:
            jj,j,adt=fullcheck(val,c,item['rho'],k)
            name=kind+str(item['step'])
            designs[name]=item['rho']
            allscores[name]=jj
            rho=lift(item['rho'])
            row={p:item[p] for p in ['step','online','coarse','connected','volume','pred']}
            row.update(truth=j,audit_seconds=adt,order=item['order'].tolist(),checks={})
            feasible=item['connected'][0] and item['volume']<=.430001
            for method,judge in judges.items():
                t=perf_counter()
                if feasible:
                    answer,lo,hi,visited=judge.check(c,rho,k,target,item['order'])
                    assert answer==(j<=target),(seed,kind,item['step'],method,target,j)
                    scale=max(1.,float(np.max(jj)))
                    error=max(np.max(lo-jj),np.max(jj-hi))/scale
                    assert error<2e-6,(seed,kind,method,error)
                    stat=dict(solves=len(visited),seen=visited,accept=bool(answer),error=float(error),
                              lower=risk(lo,k),upper=risk(hi,k) if np.isfinite(risk(hi,k)) else None)
                else:
                    stat=dict(solves=0,seen=[],accept=False,error=0.,lower=None,upper=None)
                stat['seconds']=perf_counter()-t
                row['checks'][method]=stat
            rows.append(row)
        gen[kind]=rows
    exact={}
    reftraj=None
    for kind in ['full','static','history','transport']:
        t=perf_counter()
        cc,_,_=problem(12,seed,family)
        pol=Policy(kind,k)
        x=np.full(cc.n,.43)
        trajectory=[]
        observations=[]
        for step in range(16):
            j,g,ids,amb=pol.run(cc,x)
            trajectory.append(x.copy())
            observations.append(dict(j=float(j),ids=ids,ambiguous=amb,solves=cc.solves,seconds=perf_counter()-t))
            if step<15:
                x=oc(cc.sys.mesh,x,g,move=.1)
        if reftraj is None:
            reftraj=np.array(trajectory)
        err=float(np.max(abs(np.array(trajectory)-reftraj)))
        assert err<1e-6,(seed,kind,err)
        exact[kind]=dict(trace=observations,err=err)
    np.savez_compressed(ROOT/f'{seed}.npz',**designs,**{'values_'+name:y for name,y in allscores.items()})
    row=dict(seed=seed,family=family,k=k,refs=refs,target=target,refcost=refcost,setup=fine_setup,coercivity=coef_time,
             generators=gen,exact=exact,seconds=perf_counter()-begin,cpu=process_time()-cpu,
             maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    tmp=ROOT/f'{seed}.tmp'
    tmp.write_text(json.dumps(row,allow_nan=False))
    tmp.replace(ROOT/f'{seed}.json')
    print(seed,family,round(row['seconds'],2),'s',flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--start',type=int,default=0)
    args.add_argument('--end',type=int,default=128)
    a=args.parse_args()
    for idx in range(a.start,a.end):
        if not (ROOT/f'{82000+idx}.json').exists():
            ticket(idx)
