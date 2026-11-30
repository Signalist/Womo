"""A single hidden regional split leaves a convex scalar minimization."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from elastic import HERE,N,K,risk
from stopped import catalogue
from propose import proposals
from qualify import field


def pair_extremes(r,p,a,b,k):
    mass=p[a]+p[b]
    denom0=r@p+(r[:,b]-r[:,a])*p[a]
    delta=r[:,a]-r[:,b]
    inv=1/r
    u0=inv@p+(inv[:,b]-inv[:,a])*p[a]
    um=u0+(inv[:,a]-inv[:,b])*mass
    upper=max(risk(u0,k),risk(um,k))
    left,right=0.,mass
    lower,best=-np.inf,np.inf
    zbest=0.
    for _ in range(64):
        z=(left+right)/2
        den=denom0+delta*z
        values=1/den
        active=np.argpartition(values,-k)[-k:]
        value=values[active].mean()
        slope=-(delta[active]/den[active]**2).mean()
        if value<best:
            best,zbest=value,z
        # A global supporting line is valid even at a tail tie.
        # The subgradient sign keeps a true minimizer in [left,right].
        lower=max(lower,value+min((left-z)*slope,(right-z)*slope))
        if best-lower<=1e-12*(1+abs(best)):
            break
        if slope<0:
            left=z
        else:
            right=z
    return lower,best,upper,zbest,(0. if risk(u0,k)>=risk(um,k) else mass)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=HERE)
    output=parser.parse_args().output
    output.mkdir(parents=True,exist_ok=True)
    t,cpu=perf_counter(),process_time()
    ref=json.loads((HERE/'elastic.json').read_text())
    arch=json.loads((HERE/'ambiguity.json').read_text())['rows']
    ids=np.arange(288).reshape(12,24)
    pairs=np.concatenate([np.stack((ids[:,:-1],ids[:,1:]),axis=-1).reshape(-1,2),
                          np.stack((ids[:-1,:],ids[1:,:]),axis=-1).reshape(-1,2)])
    rows=[]
    for r,orig in zip(ref,arch,strict=True):
        label=orig['tests']['near']['full']['label']
        result=dict(seed=r['seed'],full=label,neighbors=len(pairs),pivotal=[])
        if label!='opposite':
            cat,_=catalogue(12,r['seed'],r['family'],r['defect'])
            design=proposals(r['seed'],r['family'],'galerkin',16,[16],count=N)[0]
            base=1e-9+(1-1e-9)*design['rho']**3
            w=field(cat,base)
            p=w.primal*base
            p/=p.sum()
            target=r['targets']['near']['target']/r['scores'][0]
            rlo=orig['tests']['near']['full']['lo']
            inv=1/cat.maps
            u=inv@p
            # For an accepting full record a merge can only remove acceptance.
            # All candidate upper endpoints can be evaluated together.
            a,b=pairs.T
            shifts=(inv[:,b]-inv[:,a]).T
            ends=np.stack([u+shifts*p[a,None],u-shifts*p[b,None]])
            upper=np.partition(ends,-K,axis=2)[:,:,-K:].mean(axis=2).max(axis=0)
            examine=np.flatnonzero(upper>target-1e-8) if label=='accept' else np.arange(len(pairs))
            for idx in examine:
                a,b=map(int,pairs[idx])
                lo,hi,up,zmin,zmax=pair_extremes(cat.maps,p,a,b,K)
                assert hi-lo<1e-9 and abs(up-upper[idx])<1e-10,(r['seed'],idx,lo,hi,up,upper[idx])
                if lo>target+1e-8 or up<target-1e-8:
                    continue
                assert hi<target-1e-8 and up>target+1e-8
                result['pivotal'].append(dict(pair=[a,b],lower=hi,upper=up,
                    total=p[a]+p[b],accept_allocation=zmin,reject_allocation=zmax))
            result.update(proposer=design['coarse'],nominal=cat.solves,target=target,full_lower=rlo)
        rows.append(result)
    (output/'pairs.json').write_text(json.dumps(dict(rows=rows,cpu=process_time()-cpu,wall=perf_counter()-t)))
    print(len(pairs),sum(bool(r['pivotal']) for r in rows),sum(len(r['pivotal']) for r in rows))


if __name__=='__main__':
    main()
