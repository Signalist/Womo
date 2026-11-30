"""Replay every threshold-pivotal single merge with a client that never gets the hidden share."""
import argparse
import json
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from elastic import HERE,N,K,risk,deploy
from stopped import catalogue
from pair import pair_extremes
from propose import proposals
from qualify import field,coercivity


def release(cat,source,a,b):
    obs=field(cat,source)
    energy=source*obs.primal
    energy[b]+=energy[a]
    energy[a]=0.
    return np.delete(energy,a),obs.work,obs.resid


def client(r,packed,a,b,work,resid,scale,low,high):
    energy=np.insert(packed,a,0.)
    total=energy.sum()
    p=energy/total
    rden=r@p
    rmax=rden+np.maximum(0,r[:,a]-r[:,b])*p[b]
    inv=1/r
    imax=inv@p+np.maximum(0,inv[:,a]-inv[:,b])*p[b]
    guard=resid*scale
    raw=imax*total
    l=work**2/(total*rmax)*(1-1e-10)-1e-11
    h=(np.sqrt(raw)*(1+1e-10)+guard)**2+1e-11
    np.maximum(low,l,out=low)
    np.minimum(high,h,out=high)
    lower,_,upper,_,_=pair_extremes(r,p,a,b,K)
    safe_lo=lower*work**2/total*(1-2e-10)-1e-10
    safe_hi=upper*total*(1+3e-10)+np.max(2*(1+1e-10)*np.sqrt(raw)*guard+guard**2)+1e-10
    return max(risk(low,K),safe_lo),min(risk(high,K),safe_hi)


def replay(cat,base,a,b,target,truth):
    start=perf_counter()
    young=cat.maps*base
    scale=np.sqrt((1/young).max(axis=1)/cat.lam)
    low,high=np.zeros(N),np.full(N,np.inf)
    ids,history=[],[]
    pending=np.ones(N,dtype=bool)
    j=-1
    low_risk,high_risk=-np.inf,np.inf
    while True:
        source=base if j<0 else young[j]
        packed,work,err=release(cat,source,a,b)
        assert len(packed)==cat.n-1
        l,h=client(young/source,packed,a,b,work,err,scale,low,high)
        low_risk,high_risk=max(low_risk,l),min(high_risk,h)
        ids.append(j)
        history.append((low_risk,high_risk))
        assert low_risk<=truth+1e-9 and high_risk>=truth-1e-9
        if low_risk>target or high_risk<=target:
            break
        assert pending.any()
        j=int(np.argmax(np.where(pending,high,-np.inf)))
        pending[j]=False
    assert (high_risk<=target)==(truth<=target)
    return dict(ids=ids,intervals=history,seconds=perf_counter()-start)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=HERE)
    output=parser.parse_args().output
    output.mkdir(parents=True,exist_ok=True)
    t,cpu=perf_counter(),process_time()
    pairs=json.loads((HERE/'pairs.json').read_text())
    original={r['seed']:r for r in json.loads((HERE/'elastic.json').read_text())}
    rows=[]
    for record in pairs['rows']:
        if not record['pivotal']:
            continue
        seed=record['seed']
        r=original[seed]
        cat,_=catalogue(12,seed,r['family'],r['defect'])
        cat.lam=coercivity(cat)
        item=proposals(seed,r['family'],'galerkin',16,[16],count=N)[0]
        base=1e-9+(1-1e-9)*item['rho']**3
        target=r['targets']['near']['target']
        pivotal=[v['pair'] for v in record['pivotal']]
        adjacent=[[j,j+1] for j in range(cat.n-1) if j%24!=23]+[[j,j+24] for j in range(cat.n-24)]
        control=next(v for v in adjacent if v not in pivotal)
        full=deploy(cat,base,K,target,'full',False)
        assert len(full['ids'])==1
        out=[]
        for pair in [*pivotal,control]:
            path=replay(cat,base,*pair,target,r['risk'])
            assert (len(path['ids'])>1)==(pair in pivotal)
            out.append(dict(pair=pair,pivotal=pair in pivotal,**path))
        rows.append(dict(seed=seed,proposer=item['coarse'],paid=cat.solves,full=full['ids'],merges=out))
    (output/'pair_replay.json').write_text(json.dumps(dict(rows=rows,wall=perf_counter()-t,cpu=process_time()-cpu)))
    from collections import Counter
    print(dict(Counter(len(p['ids'])-1 for r in rows for p in r['merges'] if p['pivotal'])))


if __name__=='__main__':
    main()
