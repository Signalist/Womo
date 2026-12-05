"""Check prefix stopping, acquisition costs, coverage and a strict same-price separation."""
import csv
import json
from math import comb, expm1, log

import numpy as np
from scipy.stats import binom, hypergeom

from scalar_audit import ALPHA, RESULTS, Windows, archives, purchase


def endpoint(hits, n):
    left,right = 0.,1.
    for _ in range(70):
        mid = (left+right)/2
        if binom.cdf(hits,n,mid) > float(ALPHA):
            left = mid
        else:
            right = mid
    return right


def prefix_intervals(data):
    # Independent prefix reconstruction, using all coordinates for the audit of the audit.
    deviations = abs(data.chosen-data.hidden)/data.unit
    gain = (abs(data.truth[:,:,None]-data.chosen)-abs(data.truth[:,:,None]-data.hidden))/data.unit
    n,m,_ = gain.shape
    lows, highs = np.empty((n,m+1)),np.empty((n,m+1))
    for k in range(m+1):
        known = data.known + gain[:,:k].sum(1)
        future = deviations[:,k:].sum(1)
        lows[:,k] = np.clip((known-future).max(1),0,1)
        highs[:,k] = np.clip((known+future).max(1),0,1)
    return lows,highs


def check(name,data,r,idx):
    lo,hi = prefix_intervals(data)
    n,m = len(data.priority),data.truth.shape[1]
    ranks = np.argsort(-data.priority,kind="stable")
    b,t = r["budget"],r["cutoff"]
    s = b//4
    core,tail = ranks[:b-s],ranks[b-s:]
    floor = np.maximum(lo[:,0],t)
    widths = np.maximum(hi[:,0]-floor,0)
    total = widths[tail].sum()
    y = lo[:,-1]
    ledger = np.genfromtxt(RESULTS/f"scalar_{name}_windows.csv",delimiter=",",names=True)
    np.testing.assert_allclose(ledger['utility'],y,atol=2e-12)
    np.testing.assert_allclose(ledger['priority'],data.priority,atol=2e-12)
    with (RESULTS/f"scalar_{name}_trials.csv").open() as f:
        entries = list(csv.DictReader(f))
    n_trials = r['partial']['trials']
    windows = np.random.default_rng(734210+idx).choice(tail,n_trials,p=widths[tail]/total)
    coins = floor[windows]+np.random.default_rng(734310+idx).random(n_trials)*widths[windows]
    for mode in ('partial','short','whole'):
        depth = np.zeros(n,int)
        depth[core] = m
        cash = m*s
        marks = []
        rows = [entry for entry in entries if entry['mode']==mode]
        assert len(rows) == r[mode]['trials']
        for row,i,coin in zip(rows,windows[:len(rows)],coins[:len(rows)],strict=True):
            assert int(row['window'])==i and abs(float(row['threshold'])-coin)<1e-12
            needed = np.flatnonzero((lo[i]>coin)|(hi[i]<=coin))[0] if mode!='whole' else m
            buy = min(cash,max(0,needed-depth[i]))
            depth[i] += buy
            cash -= buy
            assert buy == int(row['new_scalars'])
            answer = 1 if lo[i,depth[i]]>coin else (0 if hi[i,depth[i]]<=coin else -1)
            assert answer==int(row['answer'])
            assert answer<0 or answer==int(y[i]>coin)
            marks.append(answer)
        for i in tail:
            buy = min(cash,m-depth[i])
            depth[i] += buy
            cash -= buy
            if not cash:
                break
        assert cash==0 and depth.sum()==b*m and np.array_equal(depth,ledger[f'{mode}_depth'])
        low,upper = lo[np.arange(n),depth],hi[np.arange(n),depth]
        np.testing.assert_allclose(low,ledger[f'{mode}_lower'],atol=1e-11)
        np.testing.assert_allclose(upper,ledger[f'{mode}_upper'],atol=1e-11)
        actual = y[depth==m].sum()
        tail_probability = endpoint(sum(x!=0 for x in marks),len(marks))
        limit = min(np.sort(upper)[-b:].sum(),b*t+np.maximum(y[core]-t,0).sum()+
                    np.maximum(lo[tail,0]-t,0).sum()+total*tail_probability)
        np.testing.assert_allclose([actual,actual/limit],[r[mode]['obtained'],r[mode]['binomial_certificate']],atol=1e-10)
    return dict(windows=n,scalar_cost_per_arm=b*m,comparisons=len(entries))


def separation():
    b,s,m,h,tail_size = 128,32,120,32,8192
    n = b-s+tail_size
    weights = np.r_[.24,.24,.14,np.full(m-3,.38/(m-3))]
    menu = np.column_stack((np.zeros(m),weights,np.zeros(m)))[None,:,:]
    pred = np.broadcast_to(menu,(n,m,3))
    truth = np.zeros((n,m))
    truth[:h] = weights
    radius = np.concatenate((np.cumsum(abs(menu[:,::-1]),axis=1)[:,::-1],np.zeros((1,1,3))),axis=1)
    data = Windows(np.zeros(n),np.zeros((n,3)),pred,pred[:,:,:1],truth,np.broadcast_to(radius,(n,m+1,3)),1.)
    count = s*m//3
    draws = np.random.default_rng(830330).integers(b-s,n,size=count)
    thresholds = np.random.default_rng(830331).random(count)
    result,trace,_ = purchase(data,np.arange(n),b,0.,draws,thresholds,False)
    assert all(row[2]==0 and row[3]<=3 for row in trace)
    assert result['obtained']==h and result['scalar_cost']==b*m
    guarantee = h/(h+tail_size*(-expm1(log(float(ALPHA))/count)))
    np.testing.assert_allclose(guarantee,result['certificate'],atol=1e-12)
    # Force exhaustion before the fixed trial count with no repeated windows.
    extra = 4000
    overflow, rows, _ = purchase(data,np.arange(n),b,0.,np.arange(b-s,b-s+extra),
                                 np.full(extra,.01),False)
    unresolved = extra-count
    assert sum(row[2]<0 for row in rows)==unresolved and overflow['hits']==0
    assert overflow['scalar_cost']==b*m and overflow['obtained']==h
    expected_upper = min(b, h+tail_size*endpoint(unresolved,extra))
    np.testing.assert_allclose(overflow['upper'],expected_upper,atol=1e-10)
    j=h+1
    miss = comb(tail_size-b,j)/comb(tail_size,j)
    np.testing.assert_allclose(miss,hypergeom.pmf(0,tail_size,j,b),atol=1e-11)
    return dict(budget=b,scalars_per_window=m,original_oracle=h,alternative_oracle=h+j,
                affected_windows=j,candidate_windows=tail_size,relative_target=.5,
                full_power_upper=float(ALPHA)/miss,scalar_certificate=guarantee,
                scalar_power_at_target=1.,hidden_coordinates_with_disagreement=int(np.count_nonzero(weights)),
                trials=count,overflow_unresolved_checked=unresolved)


def main():
    reports = json.loads((RESULTS/'scalar_audit.json').read_text())
    checks = {name:check(name,data,reports[name],idx) for idx,(name,data,_) in enumerate(archives(False))}
    out = dict(paid_replay=checks,constructed_separation=separation())
    (RESULTS/'scalar_audit_check.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out,flush=True)


if __name__=='__main__':
    main()
