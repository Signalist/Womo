"""Classify one real nominal release against the sharp signature-only risk envelope."""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from scipy.optimize import linprog
from elastic import HERE, TAILS, K, N, FAMILIES, risk
from propose import problem, proposals
from qualify import field

GUARD=1e-8


def decide(r,energy,labels,target):
    # All compliances and the threshold are in nominal-compliance units.
    sets=[np.flatnonzero(labels==g) for g in np.unique(labels)]
    masses=np.array([energy[group].sum() for group in sets])
    inv=1/r
    mean_inv=inv[TAILS].mean(axis=1)
    per_group=np.stack([mean_inv[:,g].max(axis=1) for g in sets],axis=1)
    winner=int(np.argmax(per_group@masses))
    series=np.zeros_like(energy)
    for g,m in zip(sets,masses):
        series[g[np.argmax(mean_inv[winner,g])]]=m
    upper=risk(inv@series,K)
    assert abs(upper-(per_group@masses).max())<1e-10
    if upper<target-GUARD:
        return 'accept',0,upper,None,series,None
    p=np.zeros_like(energy)
    for g,m in zip(sets,masses):
        p[g]=m/len(g)
    A=np.zeros((len(sets),len(p)+1))
    for i,g in enumerate(sets):
        A[i,g]=1
    slopes=[]
    intercepts=[]
    dual=-np.inf
    for iteration in range(101):
        den=r@p
        values=1/den
        f=risk(values,K)
        if f<target-GUARD and upper>target+GUARD:
            return 'opposite',iteration,upper,f,series,p
        active=np.argpartition(values,-K)[-K:]
        slope=-(r[active]/den[active,None]**2).mean(axis=0)
        intercept=f-slope@p
        slopes.append(slope)
        intercepts.append(intercept)
        def bound(d,b):
            return b+sum(m*d[g].min() for g,m in zip(sets,masses))
        dual=max(dual,bound(slope,intercept))
        if dual>target+GUARD:
            return 'reject',iteration,upper,dual,series,None
        if iteration==100:
            break
        columns=np.column_stack([slopes,-np.ones(len(slopes))])
        lp=linprog(np.r_[np.zeros_like(p),1.],A_ub=columns,b_ub=-np.array(intercepts),
                   A_eq=A,b_eq=masses,bounds=[(0,None)]*len(p)+[(None,None)],method='highs')
        assert lp.success,lp.message
        weights=np.maximum(-lp.ineqlin.marginals,0.)
        weights/=weights.sum()
        dual=max(dual,bound(weights@np.array(slopes),weights@intercepts))
        if dual>target+GUARD:
            return 'reject',iteration+1,upper,dual,series,None
        p=np.maximum(lp.x[:-1],0.)
        for g,m in zip(sets,masses):
            p[g]*=m/p[g].sum()
    return 'unresolved',100,upper,dual,series,None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=HERE)
    outdir=parser.parse_args().output
    outdir.mkdir(parents=True,exist_ok=True)
    t,cpu=perf_counter(),process_time()
    data=json.loads((HERE/'elastic.json').read_text())
    out=[]
    vectors={}
    y,x=np.indices((12,24))
    quads=(2*(y>=6)+(x>=12)).ravel()
    split=np.where((quads==0)&(x.ravel()>=6),4,quads)
    patch=(4*(y//4)+x//6).ravel()
    for row in data:
        seed=row['seed']
        cat,_,_=problem(12,seed,row['family'],N)
        des=proposals(seed,row['family'],'galerkin',16,[16],count=N)[0]
        if row['defect']:
            cat.maps=np.where(np.arange(N)[:,None]==patch,.35,1.)
        base=1e-9+(1-1e-9)*des['rho']**3
        wf=field(cat,base)
        en=wf.primal*base
        assert abs(en.sum()/row['scores'][0]-1)<1e-9
        en/=en.sum()
        obs={}
        for name,tar in row['targets'].items():
            target=tar['target']/row['scores'][0]
            local={}
            for mode,labels in [('four',quads),('split',split)]:
                verdict,its,upper,primal_dual,pmax,pmin=decide(cat.maps,en,labels,target)
                local[mode]=dict(label=verdict,lp=its,upper=upper,lower_test=primal_dual)
                if verdict=='opposite':
                    # Strictly positive series/parallel material allocations on both witnesses.
                    for word,p in [('accept',pmin),('reject',pmax)]:
                        pos=(1-1e-9)*p+1e-9*en
                        assert np.all(pos>0) and np.max(abs(np.bincount(labels,weights=pos)-np.bincount(labels,weights=en)))<1e-11
                        if word=='accept':
                            assert risk(1/(cat.maps@pos),K)<target
                        else:
                            assert risk((1/cat.maps)@pos,K)>target
                        vectors[f'{seed}_{name}_{mode}_{word}']=pos
            lo=risk(1/(cat.maps@en),K)
            hi=risk((1/cat.maps)@en,K)
            full='accept' if hi<target-GUARD else 'reject' if lo>target+GUARD else 'opposite'
            assert full!='opposite' or (lo<target-GUARD and hi>target+GUARD)
            local['full']=dict(label=full,lo=lo,hi=hi)
            if local['four']['label'] in ('accept','reject'):
                assert local['four']['label']==local['split']['label']==full
            if local['split']['label'] in ('accept','reject'):
                assert local['split']['label']==full
            obs[name]=local
        out.append(dict(seed=seed,tests=obs,proposer=des['coarse'],nominal=cat.solves))
    (outdir/'ambiguity.json').write_text(json.dumps(dict(rows=out,wall=perf_counter()-t,cpu=process_time()-cpu)))
    np.savez_compressed(outdir/'witnesses.npz',**vectors)
    print(len(out),len(vectors))


if __name__=='__main__':
    main()
