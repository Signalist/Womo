"""Compare the threshold tests in full inverse design at a held-independent target."""
import argparse
import hashlib
import sys
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from elastic import HERE, FAMILIES, TAILS, N, K, groups, run_rows
from loop import connection
from majorize import MajorPolicy
from pcg import pcg_check
from prepare import get_constant
from propose import problem
from qualify import field, intervals, risk
from validation import Validator

BASELINE={'iid':23.37822,'clamp':82.61397,'localized':77.46280,'load':17.18069}
CHECKS=(1,5,10,16,24,36,48)
METHODS=('box','simple','joint','full','pcg','direct')


def catalogue(ny,seed,fam,defect):
    cat,support,_=problem(ny,seed,fam,N)
    if defect:
        y,x=np.indices((ny,2*ny))
        patch=(4*(3*y//ny)+2*x//ny).ravel()
        cat.maps=np.where(np.arange(N)[:,None]==patch,.35,1.)
    return cat,support


def proposals_for(coarse,support):
    policy=MajorPolicy('galerkin',K)
    x=np.full(coarse.n,.43)
    for st in range(1,CHECKS[-1]+1):
        _,ids,_,nx,_=policy.run(coarse,x)
        if st in CHECKS:
            rho=coarse.modulus(x)[0]
            valid=rho.mean()<=.430001 and connection(rho,12,support)[0]
            fine=rho.reshape(12,24).repeat(2,0).repeat(2,1).ravel()
            order=np.r_[ids,np.setdiff1d(np.arange(N),ids)]
            yield st,fine,bool(valid),order
        x=nx


class Regional:
    def __init__(self,maps,mode):
        self.maps=maps
        self.mode=mode
        self.cache={}

    def public(self,j):
        if j not in self.cache:
            source=1. if j<0 else self.maps[j]
            ratios=groups(self.maps/source,True)
            inv=1/ratios
            data=dict(max_ratio=ratios.max(axis=2),max_inv=inv.max(axis=2))
            if self.mode!='box':
                data.update(ratios=ratios,inv=inv,mean=ratios.mean(axis=2),
                            mean_inv=inv.mean(axis=2),cheap=np.partition(inv,-K,axis=0)[-K:].mean(axis=0).max(axis=1))
            self.cache[j]=data
        return self.cache[j]

    def bounds(self,j,energy,work,guard,lo,hi,target):
        tab=self.public(j)
        raw=tab['max_inv']@energy
        a=work**2/(tab['max_ratio']@energy)*(1-1e-10)-1e-11
        b=(np.sqrt(raw)*(1+1e-10)+guard)**2+1e-11
        np.maximum(a,lo,out=lo)
        np.minimum(b,hi,out=hi)
        low,high=risk(lo,K),risk(hi,K)
        if self.mode=='box' or low>target or high<=target:
            return low,high
        den=tab['mean']@energy
        active=np.argpartition(work**2/den,-K)[-K:]
        slope=-(work**2*tab['ratios'][active]/den[active,None,None]**2).mean(axis=0)
        tangent=2*(work**2/den[active]).mean()+slope.min(axis=1)@energy
        low=max(low,tangent*(1-2e-10)-1e-10)
        corr=np.max(2*(1+1e-10)*np.sqrt(raw)*guard+guard**2)
        def outward(v):
            return v*(1+3e-10)+corr+1e-10
        high=min(high,outward(tab['cheap']@energy))
        if self.mode=='joint' and low<=target<high and risk(tab['mean_inv']@energy,K)<=target:
            if 'extreme' not in tab:
                tab['extreme']=tab['inv'][TAILS].mean(axis=1).max(axis=2)
            high=min(high,outward(np.max(tab['extreme']@energy)))
        return low,high


def certify(fine,rho,target,order,mode,regional):
    if mode=='pcg':
        ans,n,tri=pcg_check(fine,rho,K,target,order)
        return bool(ans),n,tri,[]
    base=1e-9+(1-1e-9)*rho**3
    young=base*fine.maps
    lo,hi=np.zeros(N),np.full(N,np.inf)
    ids=[]
    if mode=='direct':
        for j in order:
            j=int(j)
            u=fine.displacement(young[j])
            lo[j]=hi[j]=np.sum(fine.force*u)
            ids.append(j)
            if risk(lo,K)>target:
                break
        return bool(risk(lo,K)<=target),len(ids),0,ids
    scale=np.sqrt((1/young).max(axis=1)/fine.lam)
    pending=np.ones(N,dtype=bool)
    j=-1
    while True:
        source=base if j<0 else young[j]
        data=field(fine,source)
        ids.append(j)
        if mode=='full':
            a,b=intervals(data,young,1/young,scale,'full')
            np.maximum(lo,a,out=lo)
            np.minimum(hi,b,out=hi)
            low,high=risk(lo,K),risk(hi,K)
        else:
            energy=groups(source*data.primal,True).sum(axis=1)
            low,high=regional.bounds(j,energy,data.work,data.resid*scale,lo,hi,target)
        if low>target or high<=target:
            return bool(high<=target),len(ids),0,ids
        assert pending.any()
        j=int(np.argmax(np.where(pending,hi,-np.inf)))
        pending[j]=False


def density_id(rho):
    return hashlib.sha256(rho.tobytes()).hexdigest()


def run(seed,fam,defect,target,mode):
    t=perf_counter()
    coarse,s=catalogue(12,seed,fam,defect)
    fine,_=catalogue(24,seed,fam,defect)
    if mode!='direct':
        fine.lam=get_constant(fine,HERE.parent/'results'/'mesh_constants.json')
    regional=Regional(fine.maps,mode) if mode in ('box','simple','joint') else None
    steps=[]
    paid=tri=0
    for st,rho,ok,order in proposals_for(coarse,s):
        ans=False
        path=[]
        if ok:
            ans,n,v,path=certify(fine,rho,target,order,mode,regional)
            paid+=n
            tri+=v*fine.force.shape[1]
        steps.append(dict(step=st,accept=ans,feasible=ok,density=density_id(rho),ids=path))
        if ans:
            break
    seconds=perf_counter()-t
    assert mode=='pcg' or paid==fine.solves
    return dict(steps=steps,fine=paid,tri_rhs=tri,coarse=coarse.solves,seconds=seconds,
                capped=min(seconds,.3) if ans else .3,accept=ans,within=ans and seconds<=.3)


def experiment(seed,i):
    t,cpu=perf_counter(),process_time()
    family=FAMILIES[i%4]
    defect=i//4%2==1
    factor=(1.1,1.5)[i//8%2]
    target=BASELINE[family]*factor
    coarse,s=catalogue(12,seed,family,defect)
    fine,_=catalogue(24,seed,family,defect)
    validator=Validator(24,s)
    audit={}
    for st,rho,ok,_ in proposals_for(coarse,s):
        scores=validator.band_values(rho,fine.maps,fine.Z)
        audit[st]=dict(risk=risk(scores,K),scores=scores.tolist(),density=density_id(rho),feasible=ok)
    runs={}
    for method in np.random.default_rng(seed+443003).permutation(METHODS):
        runs[str(method)]=row=run(seed,family,defect,target,method)
        for step in row['steps']:
            ref=audit[step['step']]
            assert step['density']==ref['density'] and step['feasible']==ref['feasible']
            assert step['accept']==(ref['feasible'] and ref['risk']<=target)
    for a,b in zip(runs['joint']['steps'],runs['box']['steps']):
        assert a['ids']==b['ids'][:len(a['ids'])]
    assert len({(r['accept'],len(r['steps']),r['coarse']) for r in runs.values()})==1
    return dict(seed=seed,family=family,defect=defect,factor=factor,target=target,audit=audit,
                audit_fine=N*len(audit),audit_coarse=coarse.solves,methods=runs,
                wall=perf_counter()-t,cpu=process_time()-cpu)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true')
    p.add_argument('--output',type=Path,default=HERE)
    a=p.parse_args()
    run_rows(a.output/('pilot_stopped.json' if a.dev else 'stopped.json'),
             105900 if a.dev else 106000,4 if a.dev else 64,
             lambda s,i:experiment(s,5*i if a.dev else i))
