"""Screen and verify without evaluator labels. Only scores from completed exact calls enter hybrid incumbents."""
import time
import numpy as np
from common import *
def order_to_review(method,cheap,linear,k,rng,beta):
    order=np.argsort(cheap);k=min(k,len(order))
    if method in ('topk','no_disagreement'):return order[:k]
    if method=='random_review':
        top=order[:max(1,(k+1)//2)]
        return np.r_[top,rng.choice(order[len(top):],k-len(top),replace=False)].astype(int)
    contrast=linear-cheap
    corrected=cheap+beta[0]+beta[1]*cheap+beta[2]*contrast
    optimistic=corrected-.35*np.abs(contrast)
    # Preserve the cheap champion. Spend the rest on calibrated low cost and disagreement.
    return np.r_[order[0],[i for i in np.argsort(optimistic) if i!=order[0]][:k-1]].astype(int)
def make_plan(u,target,hold,method,fs,weights,tier,mode,seed,step,warm,cal):
    start=time.perf_counter();h=len(target);limit=cal['soft_seconds'][tier] if mode=='wall' else np.inf
    cutoff=start+limit;B=cal['unit_budgets'][tier];rates=cal['per_candidate_seconds'];ratio=h/3
    trained=lambda a:cost(rollout(u,a,'burgers',hold,'direct',fs,weights),a,target,hold)
    linear=lambda a:cost(rollout(u,a,'burgers',hold,'linear'),a,target,hold)
    exact=lambda a:cost(rollout(u,a,'burgers',hold,'numeric'),a,target,hold)
    result=warm.copy();incumbent=np.inf;late=0;counts={'cheap':0,'linear':0,'exact':0};accepted=0
    def consider(a,v):
        nonlocal result,incumbent,late,accepted
        i=int(np.argmin(v))
        if time.perf_counter()>cutoff:late+=len(a);return
        accepted+=len(a)
        if np.isfinite(v[i]) and v[i]<incumbent:result=a[i].copy();incumbent=float(v[i])
    N=[24,64][tier];K=[3,8][tier]
    if method=='mpc':
        plan=classical(u,target,'burgers',hold,1);counts['linear']=1+2*h
        if time.perf_counter()<=cutoff:result=plan;accepted=1
        else:late=1
    else:
        actions=bank(seed,step,512,h,warm);rng=stream(seed,550+step)
        if method in ('linear','cheap','exact'):
            cap=min(512,max(1,int(B/rates[method]))) if mode!='wall' else 512
            batch=min(cap,{'linear':64,'cheap':16,'exact':4}[method]) if mode=='wall' else cap
            fn={'linear':linear,'cheap':trained,'exact':exact}[method]
            for j in range(0,cap,batch):
                part=actions[j:min(j+batch,cap)]
                if time.perf_counter()+.85*rates[method]*len(part)*ratio>=cutoff:break
                v=fn(part);counts[method]+=len(part);consider(part,v)
        else:
            extra=rates['linear'] if method=='adaptive' else 0.
            if mode=='work':N=min(512,max(K,int((B-rates['exact']*K)/(rates['cheap']+extra)+1e-7)))
            batches=range(0,512,N) if mode=='wall' else [0]
            for j in batches:
                part=actions[j:j+N]
                if time.perf_counter()+.8*(len(part)*(rates['cheap']+extra)+rates['exact'])*ratio>=cutoff:break
                v=trained(part);counts['cheap']+=len(part);l=None
                if method=='adaptive':l=linear(part);counts['linear']+=len(part)
                order=order_to_review(method,v,l,K,rng,cal['beta'][str(fs)])
                chunk=2 if mode=='wall' else K
                for b in range(0,len(order),chunk):
                    ids=order[b:b+chunk]
                    if time.perf_counter()+.85*rates['exact']*len(ids)*ratio>=cutoff:break
                    high=exact(part[ids]);counts['exact']+=len(ids);consider(part[ids],high)
    elapsed=time.perf_counter()-start
    return result,dict(ms=1000*elapsed,over=int(elapsed>limit),dropped=late,fallback=int(not accepted),finite_winners=accepted,cheap=counts['cheap'],linear=counts['linear'],exact=counts['exact'],transitions=h*sum(counts.values()),h=h)
