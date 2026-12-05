"""Check simultaneous cut releases, attainable replies and finite-urn costs independently."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
import json
import math

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import logsumexp
from scipy.stats import hypergeom

from leaderboard_cuts import FIRST_SEED, release_events
from leaderboard_limits import m3_inputs, m4_inputs, realize, urn_tv
from m3_transfer import panel, read_source
from m3_transfer_check import distance
from m4_archive import OUT
from m4_risk_check import public_padding
from m4_verification import Competition


def graph_checks():
    k = 4
    pairs = list(combinations(range(k),2))
    ranks = list(permutations(range(k)))
    bad, reverse = [],[]
    for directions in product((-1,0,1),repeat=len(pairs)):
        e = np.full((k,k),2)
        for (a,b),d in zip(pairs,directions):
            if d: e[(a,b) if d==1 else (b,a)] = 0
        times,sets = release_events(e,1,False)
        reported = [set(np.flatnonzero(s)) for t,s in zip(times,sets) if t==0]
        brute = [set(s) for j in range(1,k) for s in combinations(range(k),j)
                 if all(e[a,b]==0 for a in s for b in set(range(k))-set(s))]
        assert reported==brute
        assert all(x<y for x,y in zip(reported,reported[1:]))
        wrong = []
        for rank in ranks:
            incorrect = any(set(rank[:len(s)])!=s for s in reported)
            if incorrect:
                assert any(e[b,a]==0 for a,b in zip(rank,rank[1:]))
            wrong.append(incorrect)
        bad.append(wrong)
        reverse.append(e==0)
    bad,reverse = np.array(bad),np.array(reverse)
    solved = 0
    for scale in (.013,.13):
        budgets = scale*np.reshape(np.arange(1,17),(4,4))
        for j,order in enumerate(ranks):
            earlier,later = np.array([(order[a],order[b]) for a,b in pairs]).T
            opt = linprog(-bad[:,j].astype(float),A_ub=reverse[:,later,earlier].T,
                          b_ub=budgets[later,earlier],A_eq=np.ones((1,len(bad))),b_eq=[1.])
            assert opt.success
            amount = min(1.,sum(budgets[b,a] for a,b in zip(order,order[1:])))
            assert abs(-opt.fun-amount)<1e-9
            solved += 1
    e = np.full((3,3),4)
    e[2,0],e[0,1] = 0,1  # truth 0,1,2
    td,_ = release_events(e,3,False)
    ti,si = release_events(e,3,True)
    assert td[0]>3 and ti[0]==1 and si[0,2] and e[1,0]>3 and e[2,1]>3
    # A late cycle cannot retroactively erase an already announced cut.
    e[1,2] = 2
    ti,si = release_events(e,3,True)
    assert ti[0]==1 and si[0,2]
    return dict(partial_graphs=len(bad),true_orders=len(ranks),weighted_risk_linear_programs=solved,
                direct_path_counterexample=True,late_cycle_checked=True)


def urn_checks():
    count = 0
    for m in range(1,16,2):
        for d in range(1,m+1,2):
            a,b = (m+d)//2,(m-d)//2
            exact = []
            for t in range(m+1):
                denominator = math.comb(m,t)
                pmf = lambda s,n: F(math.comb(n,s)*math.comb(m-n,t-s),denominator)
                exact.append(sum(abs(pmf(s,a)-pmf(s,b)) for s in range(t+1))/2)
            assert max(abs(float(x)-y) for x,y in zip(exact,urn_tv(m,d)))<1e-12
            count += m+1
    # Directly enumerate all hidden assignments and a response-dependent probe tree.
    worlds = 0
    for total in (3,4):
        histories = {}
        for positive in combinations(range(7),total):
            unread = list(range(7))
            path = []
            while unread:
                j = unread.pop((1+2*sum(path))%len(unread))
                path.append(int(j in positive))
                histories[tuple(path)] = histories.get(tuple(path),0)+1
            worlds += 1
        for path,hits in histories.items():
            remaining = total-sum(path)
            assert hits==(math.comb(7-len(path),remaining) if 0<=remaining<=7-len(path) else 0)
    return dict(exact_budget_comparisons=count,complete_seven_row_worlds=worlds)


def switched_innovations():
    # All continuations of a four-row null, with a design switch depending on
    # earlier replies. Check the normalizer against every legal next answer.
    lo = [-3,-2,-4,-2]; hi = [2,4,2,2]
    mid = [F(x+y,2) for x,y in zip(lo,hi)]
    rad = [F(y-x,2) for x,y in zip(lo,hi)]
    nodes = 0
    for values in product(*zip(lo,hi)):
        if sum(values)>0: continue
        for depth in range(4):
            for seen in permutations(range(4),depth):
                rest = [j for j in range(4) if j not in seen]
                weights = [1,2,4,3]
                if depth>=2 and sum(values[i] for i in seen[:2])>0:
                    weights = [4,1,2,3]
                s = sum(weights[i] for i in rest)
                probabilities = [F(weights[i],s) for i in rest]
                center = sum(values[i] for i in seen)+sum(mid[i] for i in rest)
                base = max(r/q for r,q in zip([rad[i] for i in rest],probabilities))-center
                vals = [center+(values[i]-mid[i])/q for i,q in zip(rest,probabilities)]
                assert sum(q*x for q,x in zip(probabilities,vals))==sum(values)
                assert min(vals)>=-base and base>=0
                nodes += 1
    return nodes


def audit_witness(contest,record):
    point = contest=='M3'
    h,denom,f,low,high,y = (m3_inputs if point else m4_inputs)(*record['pair'])
    start = np.r_[0,h.cumsum()[:-1]]
    def native(values):
        values = values.astype(np.longdouble)
        a,u,b,v = f.astype(np.longdouble).T
        if point:
            dif = distance(b,values)-distance(a,values)
        else:
            def interval(l,r):
                width = r-l+40*np.maximum(0,l-r)
                return width+40*np.maximum(0,np.maximum(np.minimum(l,r)-values,values-np.maximum(l,r)))
            dif = interval(b,v)-interval(a,u)
        return np.add.reduceat(dif,start)/denom
    minimum,maximum = native(low),native(high)
    cap = np.minimum(-minimum,maximum)-1e-9*(1+abs(minimum)+abs(maximum))
    assert abs(abs(native(y).mean())-record['actual_absolute_mean_gap'])<1e-9
    items = [next(r for r in record['fixed_steps'] if r['step']==.01),
             next(r for r in record['matched_gap_families'] if r['imbalance']==record['strongest_matched_imbalance'])]
    verified = []
    for item in items:
        ids = np.flatnonzero(cap>=item['step'])
        m = item['pool_rows']
        assert m==len(ids)-(len(ids)%2==0)
        target = np.zeros(len(h))
        target[ids[:m]] = item['step']
        residual = np.max([abs(native(realize(h,denom,f,low,high,sign*target,point))-sign*target)
                           for sign in (1,-1)],axis=0)
        assert residual.sum()<item['imbalance']*item['step']*.01
        d = item['imbalance']
        # Compare the recurrence with the two hypergeometric CDFs at a grid of budgets,
        # including the transitions giving the reported median and fixed-budget prices.
        ts = np.unique(np.clip(np.r_[np.linspace(0,m,81).astype(int),m-5:m+1,
                        item['median_reads_lower']-1,item['smallest_fixed_budget_at_5_percent']-1],0,m))
        threshold = ts//2
        tv = hypergeom.cdf(threshold,m,(m-d)//2,ts)-hypergeom.cdf(threshold,m,(m+d)//2,ts)
        deviation = float(np.max(abs(tv-urn_tv(m,d)[ts])))
        assert deviation<2e-9
        verified.append(dict(pool=m,imbalance=d,total_error_across_all_rows=float(residual.sum()),
                             direct_cdf_budgets=len(ts),max_cdf_deviation=deviation))
    return verified


def source(contest):
    if contest=='M3':
        data = panel()[0]
        raw,_ = read_source('M3')
        tables,_ = read_source('M3Forecast')
        items = sorted(raw.values(),key=lambda r:r['sn'].item())
        ids = [r['sn'].item() for r in items]
        f = np.stack([tables[name].reindex(ids).to_numpy(float) for name in data.names],axis=-1)
        def get(i):
            return distance(f[i,:data.horizon[i]],np.asarray(items[i]['xx'])[:,None]).mean(axis=0)
        return data.names,data.horizon,data.floor,data.pad,data.span,get
    c = Competition()
    ids = np.array([j for j,name in enumerate(c.names) if name.isdigit()])
    return [c.names[i] for i in ids],c.h,c.floor[:,ids][:,:,ids],public_padding(c,ids),c.span(ids),lambda i:c.read(i)[ids]


def signed_times(lo,hi,prior,qkey,half,diff,penalty,levels):
    mid = (hi+lo)/2
    radius = (hi-lo)/2
    n = len(diff)
    err = 1e-9*(1+abs(mid).sum()+radius.sum())
    residual = diff-penalty-mid[:n]
    centers = mid.sum()+np.r_[0,np.cumsum(residual)]
    remaining = radius.sum()-np.r_[0,np.cumsum(radius[:n])]
    certain = centers-remaining>err
    inverse = np.empty(n)
    bound = np.empty(n)
    for lower,upper,weight in ((0,min(half,n),prior),(half,n,qkey)):
        if upper<=lower: continue
        mass = weight[::-1].cumsum()[::-1][lower:upper]
        cap = np.maximum.accumulate((radius/weight)[::-1])[::-1][lower:upper]
        inverse[lower:upper] = mass/weight[lower:upper]
        bound[lower:upper] = cap*mass
    updates = (centers[:n]-err+inverse*residual)/np.maximum(1e-12,bound-centers[:n]+2*err)
    assert updates.min(initial=0)>-1.000001
    logs = np.log1p(updates[:,None]*np.exp2(-np.arange(1,10))).cumsum(axis=0)
    capital = np.r_[-np.inf,logsumexp(logs,axis=1)]
    result = []
    for level in levels:
        passing = np.flatnonzero(certain|(capital>np.log(9*(1+1e-9)/level)))
        result.append(int(passing[0]) if len(passing) else len(lo)+1)
    return np.array(result)


def paid_edges(floor,pad,sequence,old,new,half,scores,levels):
    k = scores.shape[1]
    depth = len(scores)
    times = np.full((len(levels),k,k),len(sequence)+1)
    for a,b in combinations(range(k),2):
        lo = floor[sequence,a,b]-2*pad[sequence]
        hi = -floor[sequence,b,a]+2*pad[sequence]
        t1 = signed_times(lo,hi,old,new,half,scores[:,b]-scores[:,a],pad[sequence[:depth]],levels)
        t2 = signed_times(-hi,-lo,old,new,half,scores[:,a]-scores[:,b],pad[sequence[:depth]],levels)
        times[:,a,b] = np.where(t1<t2,t1,len(sequence)+1)
        times[:,b,a] = np.where(t2<t1,t2,len(sequence)+1)
    return times


def verify_cut_times(frame,edge,order,h,names,indirect):
    n = len(order)
    if indirect:
        # Earliest time each directed path exists. The first diagonal path is a cycle.
        for i in range(len(names)):
            edge = np.minimum(edge,np.maximum(edge[:,[i]],edge[[i],:]))
        cycle = np.diag(edge).min()
    else:
        cycle = n+1
    # The final out-degree order contains every directly certified initial segment.
    # For inferred sets, only comparisons available strictly before a cycle count.
    degrees = (edge<min(cycle,n)).sum(axis=1)
    rank = np.argsort(-degrees)
    for row in frame.itertuples():
        u,v = rank[:row.cut],rank[row.cut:]
        depth = int(edge[np.ix_(u,v)].max())
        if depth>=min(cycle,n):
            assert row.at_census and row.series==n
        else:
            assert depth==row.series and sorted(names[i] for i in u)==json.loads(row.membership)
        assert h[order[:row.series]].sum()==row.targets
    return len(frame)


def real_paths(contest,table):
    names,h,floor,pad,span,read = source(contest)
    n,k = len(h),len(names)
    rows = table[(table.archive==contest)&(table.seed==FIRST_SEED)]
    w = span/span.sum()+1e-6/n
    base = np.argsort(np.random.default_rng(FIRST_SEED).exponential(size=n)/w,kind='stable')
    old = w[base]
    levels = np.array([.05/(k-1),.05/math.comb(k,2)])
    budget = int(rows[rows.method!='unresolved'].series.max())
    bought = np.array([read(i) for i in base[:budget]])
    fixed = paid_edges(floor,pad,base,old,old,n,bought,levels)
    count = 0
    for method,edges,path in [('span_direct',fixed[0],False),('span_strict',fixed[1],False),('span_paths',fixed[1],True)]:
        count += verify_cut_times(rows[rows.method==method],edges,base,h,names,path)
    half = n//2
    rest = np.setdiff1d(np.arange(n),base[:half])
    unknown = (fixed[0]>half)&(fixed[0].T>half)
    pairs = np.array(list(zip(*np.where(np.triu(unknown,1)))))
    if len(pairs):
        a,b = pairs.T
        widths = 4*pad[rest,None]-floor[rest[:,None],a,b]-floor[rest[:,None],b,a]
        after = np.max(widths/widths.sum(axis=0),axis=1)+1e-6/len(rest)
        key = np.random.default_rng(np.random.SeedSequence([FIRST_SEED,1])).exponential(size=len(rest))
        take = np.argsort(key/after,kind='stable')
        order = np.r_[base[:half],rest[take]]
        after = np.r_[old[:half],after[take]]
        sample = np.array([read(i) for i in order[:rows[rows.method=='unresolved'].series.max()]])
        adaptive = paid_edges(floor,pad,order,w[order],after,half,sample,levels[:1])[0]
    else:
        order,adaptive = base,fixed[0]
    count += verify_cut_times(rows[rows.method=='unresolved'],adaptive,order,h,names,False)
    return dict(seed=FIRST_SEED,verified_releases=count,pairs_unresolved_at_switch=len(pairs))


def main():
    result = dict(graphs=graph_checks(),urns=urn_checks(),predictable_switch_nodes=switched_innovations())
    data = json.loads((OUT/'leaderboard_limits.json').read_text())
    frame = pd.read_csv(OUT/'leaderboard_cuts.csv.gz')
    for contest in ('M3','M4'):
        result[contest] = dict(witnesses=audit_witness(contest,data[contest]),paid_paths=real_paths(contest,frame))
        print(contest,result[contest],flush=True)
    (OUT/'leaderboard_cut_check.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
