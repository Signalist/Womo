"""Independent checks of finite-population validity, paid M4 prefixes and ledger faults."""
import argparse
from fractions import Fraction as F
import itertools
import json
import math

import numpy as np
import pandas as pd

from scipy.optimize import linprog

from m4_archive import OUT, prepare
from m4_verification import Competition
from m4_risk_prices import audit, miss, pool_bound


def exact_nulls():
    # Four heterogeneous bounded rows, all choices of their endpoints, every
    # without-replacement continuation. Bounds and bets use rational arithmetic.
    low,high = [-3,-2,-4,-2],[2,4,2,2]
    mid = [F(a+b,2) for a,b in zip(low,high)]
    rad = [F(b-a,2) for a,b in zip(low,high)]
    weights = [1,2,4,3]
    risks = [F(1,20),F(9,10)]
    maxima = [F(0),F(0)]
    nodes = 0
    nulls = 0
    for values in itertools.product(*zip(low,high)):
        if sum(values)>0:
            continue
        nulls += 1
        def walk(paid,rest,wealth):
            nonlocal nodes
            nodes += 1
            if not rest:
                return [F(0)]*len(risks)
            total = sum(weights[i] for i in rest)
            center = paid + sum(mid[i] for i in rest)
            b = total*max(rad[i]/weights[i] for i in rest)-center
            assert center-sum(rad[i] for i in rest)<=0
            prob = [F(weights[i],total) for i in rest]
            innovations = [center+(values[i]-mid[i])/q for i,q in zip(rest,prob)]
            assert sum(q*v for q,v in zip(prob,innovations))==sum(values)
            assert b>=0 and all(v>=-b for v in innovations)
            outcome = [F(0)]*len(risks)
            for i,q,v in zip(rest,prob,innovations):
                moved = [w*(1+F(1,2**j)*v/(b or 1)) for j,w in enumerate(wealth,1)]
                following = walk(paid+values[i],tuple(r for r in rest if r!=i),moved)
                for h,alpha in enumerate(risks):
                    outcome[h] += q*(1 if sum(moved)*alpha>9 else following[h])
            return outcome
        for h,p in enumerate(walk(0,tuple(range(4)),[F(1)]*9)):
            assert p<=risks[h]
            maxima[h] = max(maxima[h],p)
    assert maxima[-1]>0
    return dict(null_archives=nulls,tree_nodes=nodes,risks=list(map(str,risks)),largest_false_crossing=list(map(str,maxima)))


def combinatorics():
    count = 0
    for k in range(2,9):
        for perm in itertools.permutations(range(k)):
            if perm==tuple(range(k)):
                continue
            assert any(perm.index(j)>perm.index(j+1) for j in range(k-1))
            count += 1
    assert [(a,b) for a,b in zip((2,0),(0,1)) if a>b]==[(2,0)]
    cases = 0
    for m in range(1,13):
        for k in range(1,m+1):
            h = [F(math.comb(m-s,k),math.comb(m,k)) for s in range(m+1)]
            assert all(a-2*b+c>=0 for a,b,c in zip(h,h[1:],h[2:]))
            assert max(abs(float(val)-miss(m,k,s)) for s,val in enumerate(h))<1e-12
            for alpha in (F(1,100),F(1,20),F(1,10)):
                for p in (1-alpha,F(1)):
                    i = next(i for i in range(m) if h[i+1]<=alpha/p)
                    exact = p*(i+(h[i]-alpha/p)/(h[i]-h[i+1]))
                    v = pool_bound(m,k,float(alpha),p==1)
                    assert 0<=float(exact)-v<2e-6
                    cases += 1
    return dict(incorrect_permutations=count,path_only_counterexample=[2,0,1],hypergeometric_inversions=cases)


def honest_price_example():
    # Five identical series, any two corruptions can reverse the ledger.
    # Enumerate all sampling designs on the honest path, including the empty set.
    sets = [frozenset(q) for size in range(6) for q in itertools.combinations(range(5),size)]
    bad = [t for t in sets if len(t)>=2]
    misses = np.array([[q.isdisjoint(t) for q in sets] for t in bad],float)
    cost = np.array(list(map(len,sets)))
    opt = linprog(cost,A_ub=misses,b_ub=np.full(len(bad),.05),
                  A_eq=np.ones((1,len(sets))),b_eq=[1.],bounds=(0,1),method='highs')
    assert opt.success and abs(opt.fun-3.5)<1e-10
    candidate = np.array([.5/math.comb(5,s) if s in (3,4) else 0. for s in cost])
    assert abs(cost@candidate-3.5)<1e-12 and (misses@candidate).max()<=.05+1e-12
    return dict(subsets=len(sets),false_supports=len(bad),lp_cost=round(opt.fun,8),
                verified_explicit_optimum='half uniform size 3 and half uniform size 4')


def signed_crossing(lo,hi,initial,weights,paid_differences,paid_pad,level):
    # Vectorized prefix identities and log wealth. Only the paid sequence is
    # present; every later envelope depends on the public forecasts alone.
    n = len(paid_pad)
    mid = (lo+hi)/2
    rad = (hi-lo)/2
    guard = 1e-9*(1+abs(mid).sum()+rad.sum())
    residual = paid_differences-paid_pad-mid[:n]
    centers = initial+mid.sum()+np.r_[0,np.cumsum(residual)]
    widths = rad.sum()-np.r_[0,np.cumsum(rad[:n])]
    hard = centers-widths>guard
    total = np.cumsum(weights[::-1])[::-1][:n]
    bound = np.maximum.accumulate((rad/weights)[::-1])[::-1][:n]*total
    v = (centers[:n]-guard+residual*total/weights[:n])/np.maximum(1e-12,bound-centers[:n]+2*guard)
    assert v.min(initial=0)>-1.000001
    log_capital = np.log1p(v[:,None]*np.exp2(-np.arange(1,10))).cumsum(axis=0)
    passed = np.r_[False,np.logaddexp.reduce(log_capital,axis=1)>np.log(9*(1+1e-9)/level)]
    found = np.flatnonzero(hard|passed)
    return int(found[0]) if len(found) else n+1


def paid_scores(c,ids,rows):
    return np.array([c.read(i)[ids] for i in rows])


def replay(c,ids,frame,method,task):
    n,k = len(c.h),len(ids)
    seed = 2026120500
    saved = frame[(frame.seed==seed)&(frame.alpha==.05)&(frame.method==method)&(frame.task==task)].iloc[0]
    budget = int(saved.series)
    rng = np.random.default_rng(seed)
    span = c.span(ids)
    pad = public_padding(c,ids)
    discovered = method=='neighbors'
    pilot = np.array([],dtype=int) if discovered else rng.permutation(n)[:1024]
    start = paid_scores(c,ids,pilot) if len(pilot) else np.empty((0,k))
    rank = np.argsort(start.sum(axis=0),kind='stable')
    pairs = (list(itertools.combinations(range(k),2)) if discovered else [(rank[0],b) for b in rank[1:]])
    rest = np.setdiff1d(np.arange(n),pilot,assume_unique=True)
    if method=='shared':
        a,b = np.array(pairs).T
        widths = -c.floor[rest[:,None],ids[a],ids[b]]-c.floor[rest[:,None],ids[b],ids[a]]+4*pad[rest,None]
        w = (widths/widths.sum(axis=0)).max(axis=1)+1e-6/len(rest)
    elif method=='uniform':
        w = np.ones(len(rest))
    else:
        w = span[rest]/span[rest].sum()+1e-6/len(rest)
    stream = np.argsort(rng.exponential(size=len(rest))/w,kind='stable')
    rows,weights = rest[stream],w[stream]
    limit = budget-len(pilot)
    measured = paid_scores(c,ids,rows[:limit])
    assert c.h[pilot].sum()+c.h[rows[:limit]].sum()==saved.targets
    times = np.full((k,k),limit+1)
    for a,b in pairs:
        lo = c.floor[rows,ids[a],ids[b]]-2*pad[rows]
        hi = -c.floor[rows,ids[b],ids[a]]+2*pad[rows]
        for sign in ((1,-1) if discovered else (1,)):
            x,y = (a,b) if sign==1 else (b,a)
            t = signed_crossing(lo if sign==1 else -hi,hi if sign==1 else -lo,
                                (start[:,y]-start[:,x]).sum()-pad[pilot].sum(),weights,
                                measured[:,y]-measured[:,x],pad[rows[:limit]],.05/(k-1) if discovered else .05)
            times[x,y] = t
        if discovered:
            forward,backward = times[a,b],times[b,a]
            if forward>=backward:
                times[a,b] = limit+1
            if backward>=forward:
                times[b,a] = limit+1
    count = (times<=limit).sum(axis=1)
    order = np.argsort(-count,kind='stable')
    if task=='winner':
        assert count[order[0]]==k-1
        required = times[order[0],np.arange(k)!=order[0]]
        expected = str(saved.decision if discovered else saved.nominee).zfill(3)
        assert c.names[ids[order[0]]]==expected
    else:
        assert count[order].tolist()==list(range(k-1,-1,-1))
        assert ' '.join(c.names[ids[i]] for i in order)==saved.decision
        required = times[order[:,None],order][np.triu_indices(k,1)]
    assert required.max()==limit
    return dict(method=method,task=task,depth=budget,seed=seed,targets=int(saved.targets))


def public_padding(c,ids):
    low = np.minimum(c.low[:,ids].min(axis=1),c.high[:,ids].min(axis=1))
    high = np.maximum(c.low[:,ids].max(axis=1),c.high[:,ids].max(axis=1))
    return 1e-9*(1+np.add.reduceat(1+np.maximum(abs(low),abs(high)),c.offset[:-1])/c.denom)


def ledger_fault(c,ids):
    n = len(c.h)
    # The reference ledger uses raw publisher scores. Construct an alternative
    # archive by assigning actual attainable interval endpoints to one series.
    ledger = paid_scores(c,ids,range(n))
    rank = np.argsort(ledger.sum(axis=0,dtype=np.longdouble))
    floor = c.floor[:,ids][:,:,ids]
    pad = public_padding(c,ids)
    reports = []
    for task in ('winner','ranking'):
        left = np.full(len(rank)-1,rank[0]) if task=='winner' else rank[:-1]
        right = rank[1:]
        ds = ledger[:,right]-ledger[:,left]
        gaps = ds.sum(axis=0)
        damage = ds-floor[:,left,right]
        i,j = np.unravel_index(np.argmax(damage/gaps),damage.shape)
        a,b = ids[left[j]],ids[right[j]]
        sl = slice(c.offset[i],c.offset[i+1])
        l,u = np.minimum(c.low[sl],c.high[sl]),np.maximum(c.low[sl],c.high[sl])
        near = np.maximum(0,l[:,a]-l[:,b])
        far = np.maximum(0,u[:,b]-u[:,a])
        y = np.where(near>far,l[:,b],u[:,b])[:,None]
        # If J lies wholly outside I the far endpoint of J still wins.
        changed = ((c.high[sl]-c.low[sl]+40*(np.maximum(c.low[sl]-y,0)+np.maximum(y-c.high[sl],0))).sum(axis=0)/c.denom[i])[ids]
        assert abs(changed[right[j]]-changed[left[j]]-floor[i,left[j],right[j]])<4*pad[i]
        assert gaps[j]-ds[i,j]+changed[right[j]]-changed[left[j]]<0
        truth = np.argsort(ledger.sum(axis=0,dtype=np.longdouble)-ledger[i]+changed)
        candidate = rank
        if task=='winner':
            truth,candidate = truth[:1],candidate[:1]
        assert not np.array_equal(candidate,truth)
        # Independently compute the single altered row's chance of escaping inspection.
        error = 4*pad.sum()+1e-10*np.abs(ds).sum(axis=0)
        w = np.minimum(1,np.maximum(0,damage+4*pad[:,None])/(gaps-error)).max(axis=1)
        draws = math.ceil(math.log(.05)/math.log1p(-1/(w.sum()*(1+1e-10))))
        miss_prob = (1-w[i]/w.sum())**draws
        assert miss_prob<=.05
        # Exercise both realizable execution paths, including distinct-row caching.
        paths = {}
        for seed in range(2000):
            sample = np.random.default_rng(seed).choice(n,size=draws,p=w/w.sum())
            hit = bool(np.any(sample==i))
            if hit in paths:
                continue
            seen = set()
            def read(row):
                assert row not in seen
                seen.add(row)
                return changed if row==i else ledger[row]
            out,paid,full = audit(ledger,floor,pad,task,.05,np.random.default_rng(seed),read)
            assert full==hit and paid==len(seen)
            assert np.array_equal(out,truth if hit else candidate)
            paths[hit] = dict(seed=seed,series=paid)
            if len(paths)==2:
                break
        assert len(paths)==2
        reports.append(dict(task=task,series=str(c.meta.index[i]),reported_pair=[c.names[a],c.names[b]],
                            wrong_order_miss_probability=float(miss_prob),on_hit=paths[True],on_miss=paths[False]))
    return reports


def main():
    checks = dict(null_trees=exact_nulls(),combinatorics=combinatorics(),honest_price_example=honest_price_example())
    c = Competition()
    ids = np.array([i for i,name in enumerate(c.names) if name.isdigit()])
    checks['false_ledgers'] = ledger_fault(c,ids)
    primary = pd.read_csv(OUT/'m4_risk_trials.csv.gz',dtype={'nominee':str})
    other = pd.read_csv(OUT/'m4_risk_discovery_trials.csv.gz',dtype={'decision':str})
    checks['paid_prefixes'] = [replay(c,ids,primary,m,'winner') for m in ('uniform','shared')]
    checks['paid_prefixes'] += [replay(c,ids,other,'neighbors',t) for t in ('winner','ranking')]
    (OUT/'m4_risk_check.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepared',action='store_true')
    if not p.parse_args().prepared:
        prepare()
    main()
