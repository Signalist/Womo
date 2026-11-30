"""Stop at the first independently fine-qualified graded proposal."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from majorize import MajorPolicy
from loop import connection
from propose import problem
from qualify import Judge,risk,coercivity
from validation import Validator
from prepare import get_constant


def design(seed,family,target,judge_name='transport',audit=False,table=None):
    begin=perf_counter()
    fine,support,k=problem(24,seed,family)
    coarse,_,_=problem(12,seed,family)
    if judge_name!='direct':
        fine.lam=get_constant(fine,table)
    model=MajorPolicy('galerkin',k)
    judge=Judge(judge_name)
    x=np.full(coarse.n,.43)
    for step in range(1,49):
        _,ids,_,nx,_=model.run(coarse,x)
        if step in [5,10,16,24,36,48]:
            rho=coarse.modulus(x)[0]
            fine_rho=rho.reshape(12,24).repeat(2,0).repeat(2,1).ravel()
            accepts=False
            if connection(rho,12,support)[0] and rho.mean()<=.430001:
                order=np.r_[ids,np.setdiff1d(np.arange(len(fine.maps)),ids)]
                accepts,_,_,_=judge.check(fine,fine_rho,k,target,order)
            if accepts:
                break
        x=nx
    result=dict(accepted=bool(accepts),step=step,volume=float(rho.mean()),seed=seed,family=family,
                target=target,coarse=coarse.solves,fine=fine.solves,rhs=coarse.rhs+fine.rhs,
                cold_seconds=perf_counter()-begin)
    if audit:
        start=perf_counter()
        v=Validator(24,support)
        result['external_risk']=risk(v.band_values(fine_rho,fine.maps,fine.Z),k)
        result['external_seconds']=perf_counter()-start
        result['external_factors']=len(fine.maps)
    return rho,result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--family',default='iid',choices=[f+s for f in ['iid','clamp','load','localized'] for s in ['','-worst']])
    ap.add_argument('--target',type=float,required=True)
    ap.add_argument('--judge',choices=['transport','single','direct','ratio','cold'],default='transport')
    ap.add_argument('--audit',action='store_true')
    ap.add_argument('--mesh-table',type=Path)
    ap.add_argument('--save-density',type=Path)
    a=ap.parse_args()
    rho,row=design(a.seed,a.family,a.target,a.judge,a.audit,a.mesh_table)
    if a.save_density:
        np.save(a.save_density,rho.reshape(12,24))
    print(json.dumps(row,indent=2))
