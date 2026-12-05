"""Certify the M4 interval winner and ranking by purchasing complete series outcomes."""
import argparse
import gzip
from hashlib import sha256
import io
import json

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from m4_archive import CACHE, FREQUENCIES, OUT, organizer_scores, prepare


def total(x):
    return np.sum(x,axis=0,dtype=np.longdouble)


class Competition:
    def __init__(self):
        inputs=json.loads((CACHE/'inputs.json').read_text())
        if any(r['nonfinite'] for r in inputs['endpoints']):
            raise ValueError('A submitted endpoint is missing')
        self.meta=pd.read_csv(CACHE/'series.csv',index_col=0)
        self.names=[r['method'] for r in inputs['endpoints']]
        self.h=self.meta.Horizon.to_numpy()
        self.offset=np.r_[0,self.h.cumsum()]
        self.denom=self.h*self.meta.scale.to_numpy()
        shape=(self.offset[-1],len(self.names))
        self.low,self.high=(np.empty(shape) for _ in range(2))
        for i,name in enumerate(self.names):
            self.low[:,i],self.high[:,i]=np.load(CACHE/f'{name}.npy')
        self.floor=self.bounds()
        self.guard=1e-9+1e-10*np.maximum(total(abs(self.floor)),total(abs(self.floor)).T)
        self.y=np.load(CACHE/'outcomes.npy',mmap_mode='r')

    def bounds(self):
        # The raw two-hinge score equals a constant plus 40 times distance to
        # the sorted interval, including for submissions with crossed endpoints.
        n,k=len(self.h),len(self.names)
        floor=np.empty((n,k,k))
        for i in range(0,n,256):
            j=min(n,i+256)
            start=self.offset[i:j]-self.offset[i]
            block=slice(self.offset[i],self.offset[j])
            raw_l,raw_u=self.low[block],self.high[block]
            l,u=np.minimum(raw_l,raw_u),np.maximum(raw_l,raw_u)
            c=raw_u-raw_l+40*np.maximum(raw_l-raw_u,0)
            distance=np.maximum(0,np.maximum(l[:,:,None]-l[:,None,:],u[:,None,:]-u[:,:,None]))
            worst=c[:,None,:]-c[:,:,None]-40*distance
            floor[i:j]=np.add.reduceat(worst,start,axis=0)/self.denom[i:j,None,None]
        return floor

    def span(self,ids):
        widths=np.ptp(self.low[:,ids],axis=1)+np.ptp(self.high[:,ids],axis=1)
        return np.add.reduceat(widths,self.offset[:-1])/self.denom

    def read(self,i):
        panel=slice(self.offset[i],self.offset[i+1])
        l,u,y=self.low[panel],self.high[panel],self.y[panel,None]
        return (u-l+40*(np.maximum(l-y,0)+np.maximum(y-u,0))).sum(axis=0)/self.denom[i]


def run_order(order, floor, guard, names, h, read):
    # The winner and the complete leaderboard share a stream. The winner is
    # recorded before any further purchase for the more demanding full order.
    state=total(floor)
    before=state.copy()
    result={}
    targets=0
    k=len(names)
    for depth in range(len(order)+1):
        beats=state>guard
        count=beats.sum(axis=1)
        if 'winner' not in result and count.max()==k-1:
            a=int(count.argmax())
            rivals=np.flatnonzero(np.arange(k)!=a)
            r=rivals[np.argmin(before[a,rivals])]
            result['winner']=dict(series=depth,targets=targets,order=[names[a]],
                                  margin=float(state[a,rivals].min()),
                                  previous_pair=[names[a],names[r]],previous_margin=float(before[a,r]))
        if beats.sum()==k*(k-1)//2:
            ranked=np.argsort(-count)
            assert count[ranked].tolist()==list(range(k-1,-1,-1))
            left,right=ranked[:-1],ranked[1:]
            j=int(before[left,right].argmin())
            result['ranking']=dict(series=depth,targets=targets,order=[names[a] for a in ranked],
                                   margin=float(state[left,right].min()),
                                   previous_pair=[names[left[j]],names[right[j]]],
                                   previous_margin=float(before[left[j],right[j]]))
            return result
        if depth==len(order):
            raise ValueError('Fully scored menu has an uncertified tie')
        i=order[depth]
        measured=read(i)
        before=state
        state=state+((measured[None,:]-measured[:,None])-floor[i])
        targets+=int(h[i])
    raise AssertionError('Unreachable')


def reduce_set(selected, gain, margin, guard, lower, weight):
    # Each move strictly reduces cardinality. A feasible set and a dual
    # lower bound suffice to prove an optimum, irrespective of the search.
    while selected.sum()>lower:
        slack=np.asarray(margin-guard,float)
        ratio=np.maximum(gain,0)/slack
        cost=ratio.max(axis=1)
        cost[~selected]=np.inf
        i=int(cost.argmin())
        if cost[i]<1:
            selected[i]=False
            margin-=gain[i]
            continue
        inside=np.flatnonzero(selected)
        inside=inside[np.argsort(weight[inside],kind='stable')[:5000]]
        outside=np.flatnonzero(~selected)
        outside=outside[np.argsort(-weight[outside],kind='stable')[:192]]
        exchanged=False
        for j in outside:
            relaxed=slack+gain[j]
            maximum=(np.maximum(gain[inside],0)/relaxed).max(axis=1)
            for position in np.argsort(maximum,kind='stable')[:12]:
                if maximum[position]>=1:
                    break
                k=inside[position]
                fits=(gain[inside]<relaxed-gain[k]).all(axis=1)&(inside!=k)
                if fits.any():
                    l=inside[np.flatnonzero(fits)[0]]
                    selected[j]=True
                    selected[[k,l]]=False
                    margin+=gain[j]-gain[k]-gain[l]
                    exchanged=True
                    break
            if exchanged:
                break
        if not exchanged:
            break
    return selected


def price(gain, baseline, guard):
    """Primal purchase set and independently evaluated Lagrangian lower bound."""
    required=-baseline
    active=required+guard>=0
    a=gain[:,active]
    b=required[active]
    tolerance=guard[active]
    if not len(b):
        return np.zeros(len(gain),bool),dict(lower=0,upper=0,dual=[])
    scale=np.maximum(1,np.abs(b))
    normalized=a/scale
    answer=linprog(np.ones(len(gain)), A_ub=-normalized.T, b_ub=-(b+tolerance)/scale,
                   bounds=(0,1),method='highs-ipm',options={'primal_feasibility_tolerance':1e-9,
                                                          'dual_feasibility_tolerance':1e-9})
    if not answer.success:
        raise RuntimeError(answer.message)
    dual=np.maximum(0,-answer.ineqlin.marginals)/scale
    products=(a@dual).astype(np.longdouble)
    # Evaluate a dual bound for the original target; allow an outward tolerance.
    dual_value=float(np.dot(b.astype(np.longdouble),dual)-total(np.maximum(products-1,0)))
    dual_error=float(1e-7+2*np.dot(tolerance,dual)+1e-10*total(abs(products)))
    lower=int(np.ceil(dual_value-dual_error))
    selected=answer.x>1e-8
    margin=baseline+total(gain[selected])
    while np.any(margin<=guard):
        deficit=np.maximum(guard-margin,0)
        priority=(np.asarray(gain,float)/np.maximum(1,np.asarray(abs(baseline),float)))@np.asarray(deficit,float)
        priority[selected]=-np.inf
        i=int(priority.argmax())
        if selected[i]:
            raise ValueError('Could not certify rounded solution')
        selected[i]=True
        margin+=gain[i]
    selected=reduce_set(selected,gain,margin.copy(),guard,lower,np.asarray(products,float))
    margin=baseline+total(gain[selected])
    # Seek a feasible set at the already proved lower price. Only the primal
    # search restricts variables; the dual bound above still covers all rows.
    if selected.sum()>lower:
        frac=np.flatnonzero((answer.x>1e-8)&(answer.x<1-1e-8))
        nearest=np.argsort(abs(products-1),kind='stable')
        for size in (48,160,512):
            free=np.union1d(frac,nearest[:size])
            fixed=answer.x>.5
            fixed[free]=False
            need=lower-int(fixed.sum())
            if not 0<=need<=len(free):
                continue
            short=b+2*tolerance-np.asarray(total(a[fixed]),float)
            local=a[free].T
            norm=np.maximum(1,np.maximum(abs(short),abs(local).max(axis=1)))
            lhs=np.vstack((local/norm[:,None],np.ones(len(free))))
            bounds=LinearConstraint(lhs,np.r_[short/norm,need],np.r_[np.full(len(b),np.inf),need])
            fit=milp(np.zeros(len(free)),integrality=np.ones(len(free)),bounds=Bounds(0,1),
                     constraints=bounds,options={'node_limit':4096})
            if fit.x is None:
                continue
            trial=fixed.copy()
            trial[free]=fit.x>.5
            trial_margin=baseline+total(gain[trial])
            if trial.sum()==lower and np.all(trial_margin>guard):
                selected,margin=trial,trial_margin
                break
    assert int(selected.sum())>=lower
    multipliers=np.zeros(len(required))
    multipliers[active]=dual
    return selected,dict(lower=lower,upper=int(selected.sum()),dual=multipliers.tolist(),
                         dual_value=dual_value,dual_tolerance=dual_error,smallest_margin=float(margin.min()))


def write_csv(path, frame):
    with path.open('wb') as stream, gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as gz:
        with io.TextIOWrapper(gz,newline='') as text:
            frame.to_csv(text,index=False,lineterminator='\n',float_format='%.15g')


def main(prepared):
    if not prepared:
        prepare()
    contest=Competition()
    meta=contest.meta
    canonical=np.arange(len(meta))
    shuffled=np.argsort([sha256(('m4-interval-'+s).encode()).hexdigest() for s in meta.index])
    report={}
    proofs=pd.DataFrame({'series':meta.index})
    for label,ids in [('entrants',[i for i,n in enumerate(contest.names) if n.isdigit()]),
                      ('expanded',list(range(len(contest.names))))]:
        names=[contest.names[i] for i in ids]
        floor=np.ascontiguousarray(contest.floor[:,ids][:,:,ids])
        tol=contest.guard[np.ix_(ids,ids)]
        spread=contest.span(ids)
        orders=dict(canonical=canonical,hash=shuffled,span=np.lexsort((canonical,-spread)))
        runs={}
        for policy,order in orders.items():
            runs[policy]=run_order(order,floor,tol,names,contest.h,lambda i:contest.read(i)[ids])
            print(label,policy,{k:v['series'] for k,v in runs[policy].items()},flush=True)
        # Offline full scoring and the organizer workbook appear only after all policies stop.
        scores=np.array([contest.read(i)[ids] for i in canonical])
        ranking=np.argsort(total(scores))
        official=organizer_scores()
        ordered=[names[i] for i in ranking]
        assert ordered==sorted(names,key=lambda n:official[n]['rank'])
        assert all(r['ranking']['order']==ordered and r['winner']['order']==ordered[:1] for r in runs.values())
        table=[]
        for j in ranking:
            by_frequency=[float(scores[meta.SP==f,j].mean()) for f in FREQUENCIES]
            mean=float(scores[:,j].mean())
            ref=official[names[j]]
            assert abs(mean-ref['msis'])<.00005001 and np.max(abs(np.array(by_frequency)-ref['by_frequency']))<.000501
            table.append(dict(method=names[j],msis=mean,publisher=ref['msis'],by_frequency=by_frequency))
        hindsight={}
        for target in ('winner','ranking'):
            left=ranking[:-1] if target=='ranking' else np.repeat(ranking[0],len(ids)-1)
            right=ranking[1:]
            lo=floor[:,left,right]
            gain=(scores[:,right]-scores[:,left])-lo
            assert gain.min()>-1e-6
            chosen,certificate=price(gain,np.array(total(lo),float),np.array(tol[left,right],float))
            proofs[label+'_'+target]=chosen.astype(int)
            hindsight[target]=certificate
            print(label,target,'oracle',certificate['lower'],certificate['upper'],flush=True)
        report[label]=dict(scores=table,policies=runs,hindsight=hindsight)
    summary=json.loads((CACHE/'inputs.json').read_text())
    summary['menus']=report
    (OUT/'m4_verification.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    write_csv(OUT/'m4_verification_certificates.csv.gz',proofs)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepared',action='store_true',help='Reuse a local conversion of the pinned sources')
    main(parser.parse_args().prepared)
