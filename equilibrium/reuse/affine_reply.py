"""Synthesize, or separate, all allocations affine in one raw reply."""
import argparse
from fractions import Fraction as F
from math import floor
from time import process_time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, hstack

from absolute import shares, tail_costs
from before_read import PUBLIC
from compromise import Program, partition
from compromise_verify import ALLOCATION, POINT, Q, UNIT, WEIGHT
from local import M, support
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition, policies
from read_one_study import write

OUT=HERE/'affine-reply-39.json.gz'
STRENGTHS=(F(1),F(9,10),F(1,2))


def problem():
    item=next(r for r in read(PUBLIC.name) if r['panel']=='reservoir' and r['index']==39)
    idx=policies(item['row'],item['coarse']['joint'])['priced']
    return item['row'],MENU[idx]


def references(row,loc,strengths,divisions,tail_sizes=range(1,M+1),deadline=None):
    q=row['mass'][loc[0]]
    samples=[]
    for j in range(divisions+1):
        s=j*q//divisions
        sub=condition(row,loc,s)
        solver=Program(sub)
        for beta in strengths:
            alternatives=[]
            values=[]
            for k in tail_sizes:
                if deadline is not None and process_time()>=deadline:
                    raise TimeoutError('individual comparator CPU cap')
                ref,_=solver.solve(np.array([k]),None,24,inverse_contrast=float(1/beta))
                alternatives.append(ref['x'])
                values.append(float(tail_costs([beta*t for t in shares(sub,ref['x'])])[k-1]))
            samples.append(dict(s=s,beta=str(beta),xs=alternatives,values=values))
    return samples


def exact_lower(row,loc,active):
    q=row['mass'][loc[0]]
    prices=[[F(0)]*M for _ in range(2)]
    offset=F(0)
    assert active and sum(c['weight'] for c in active)==WEIGHT
    for c in active:
        s,k,beta=c['s'],c['k'],F(c['beta'])
        t=F(s,q)
        sub=condition(row,loc,s)
        competitor=tail_costs([beta*v for v in shares(sub,c['competitor'])])[k-1]
        w=F(c['weight'],WEIGHT)
        assert w>0 and len(set(c['indices']))==len(c['points'])==k
        offset-=w*competitor
        for i,n in zip(c['indices'],c['points'],strict=True):
            assert 0<=i<M and 0<=n<POINT
            u=beta*F(n,POINT)
            offset-=w/k*(u/(1-u))**2
            slope=w/k*beta/(1-u)**2
            prices[0][i]+=(1-t)*slope
            prices[1][i]+=t*slope
    for side,vec in zip((0,q),prices,strict=True):
        sub=condition(row,loc,side)
        offset+=support(sub['mass'],sub['background'],vec,sub['columns'])/Q
    return floor(UNIT*offset)


def synthesize(row,loc,strengths,divisions,max_steps,*,targets=None,tail_sizes=range(1,M+1),
               stop_at_exclusion=True,deadline=None):
    start=process_time()
    tails=np.asarray(tail_sizes,dtype=int)
    assert len(tails)>0 and list(tails)==sorted(set(tails)) and min(tails)>=1 and max(tails)<=M
    q=row['mass'][loc[0]]
    ends=[condition(row,loc,s) for s in (0,q)]
    solver=Program(ends[0])
    inc=solver.inc.toarray()
    groups=solver.groups
    n=inc.shape[1]
    eq=hstack([block_diag((groups,groups)),csr_matrix((groups.shape[0]*2,1))],format='csr')
    rhs=np.concatenate([np.asarray(e['mass'])[solver.keep]/Q for e in ends])
    backgrounds=[np.asarray(e['background'])/Q for e in ends]
    def allocated(endpoint,x):
        nums=[]
        pos=0
        for g,cols in enumerate(endpoint['columns']):
            if not solver.keep[g]:
                nums.extend([0]*len(cols))
                continue
            block=np.maximum(0.,x[pos:pos+len(cols)])
            if not block.sum():
                block=np.ones(len(cols))
            nums.extend(partition(block,endpoint['mass'][g]*ALLOCATION))
            pos+=len(cols)
        assert pos==n
        return nums
    samples=references(row,loc,strengths,divisions,tails,deadline) if targets is None else targets
    cuts=[]
    meta=[]
    bounds=[]
    init=[np.repeat(rhs[i*len(solver.active_mass):(i+1)*len(solver.active_mass)]/
          np.asarray(groups.sum(axis=1)).ravel(),np.asarray(groups.sum(axis=1)).ravel().astype(int)) for i in (0,1)]
    pair=np.concatenate(init)
    target=0.
    lower=0
    certificate=[]
    iterations=0
    for step in range(max_steps):
        if process_time()-start>=175 or (deadline is not None and process_time()>=deadline):
            break
        y0,y1=[b+inc@x for b,x in zip(backgrounds,np.split(pair,2),strict=True)]
        worst=0.
        for sample in samples:
            s,beta=sample['s'],float(F(sample['beta']))
            t=s/q
            y=(1-t)*y0+t*y1
            order=np.argsort(-y,kind='stable')
            risk=np.cumsum((beta*y/(1-beta*y))[order])/np.arange(1,M+1)
            excess=risk[tails-1]-sample['values']
            worst=max(worst,float(max(excess)))
            for j in np.where(excess>target+2e-8)[0]:
                k=int(tails[j])
                ids=order[:k]
                anchor=np.minimum(POINT-1,np.maximum(0,np.rint(POINT*y[ids]).astype(int)))
                u=beta*anchor/POINT
                g=np.zeros(M)
                g[ids]=beta/(k*(1-u)**2)
                intercept=-np.mean((u/(1-u))**2)
                h=g@inc
                cuts.append(np.r_[(1-t)*h,t*h,-1])
                bounds.append(sample['values'][j]-intercept-g@((1-t)*backgrounds[0]+t*backgrounds[1]))
                if targets is None:
                    meta.append(dict(s=s,beta=sample['beta'],k=k,indices=ids.tolist(),points=anchor.tolist(),
                                     competitor=sample['xs'][j]))
        if worst<=target+2e-8 or not cuts or (targets is not None and worst<LIMIT/UNIT-1e-8):
            break
        result=linprog(np.r_[np.zeros(2*n),1.],A_eq=eq,b_eq=rhs,A_ub=csr_matrix(cuts),
                       b_ub=bounds,bounds=(0,None),method='highs',
                       options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        if not result.success:
            raise RuntimeError(result.message)
        iterations+=1
        pair,target=result.x[:-1],result.x[-1]
        multipliers=np.maximum(0.,-result.ineqlin.marginals)
        if targets is None and multipliers.sum()>0.99:
            nonzero=np.where(multipliers>0)[0]
            rounded=partition(multipliers[nonzero],WEIGHT)
            proposal=[dict(weight=w,**meta[j]) for j,w in zip(nonzero,rounded,strict=True) if w]
            value=exact_lower(row,loc,proposal)
            if value>lower:
                lower,certificate=value,proposal
            if stop_at_exclusion and lower>LIMIT:
                break
    endpoints=[allocated(e,x) for e,x in zip(ends,np.split(pair,2),strict=True)]
    for e,x in zip(ends,endpoints,strict=True):
        shares(e,x)
    out=dict(lower=lower,tolerance=LIMIT,cuts=certificate,endpoints=endpoints,reply_mass=q,
             sampled_target=float(target),reference_lps=(len(samples)*len(tails) if targets is None else 0),master_lps=iterations,
             seconds=process_time()-start)
    return out


def run():
    out=synthesize(*problem(),STRENGTHS,8,80)
    write(OUT,out)
    print('certified lower',out['lower'],'limit',LIMIT,'master LPs',out['master_lps'],'reference LPs',out['reference_lps'],
          'CPU',round(out['seconds'],3))


def panel():
    from affine_transfer import cases
    start=process_time()
    results=[]
    lp=0
    outpath=HERE/'affine-panel.json.gz'
    for name,source,index,idx,row in cases():
        if name=='development':
            continue
        assert lp+205<=6000 and process_time()-start<600
        result=synthesize(row,MENU[idx],(F(1,2),),4,40)
        lp+=result['reference_lps']+result['master_lps']
        results.append(dict(panel=name,source=source,index=index,idx=idx,**result))
        write(outpath,results)
        print(name,source,index,idx,result['lower'],result['master_lps'],round(process_time()-start,2),flush=True)
    assert len(results)==28 and lp<=6000 and process_time()-start<600
    print('panel LPs',lp,'CPU',round(process_time()-start,3))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',action='store_true')
    if p.parse_args().panel:
        panel()
    else:
        run()
