"""Construct two-composition lower bounds from attainable series replies."""
from hashlib import sha256
import json
import math

from numba import njit
import numpy as np
import pandas as pd

from m3_transfer import metric, read_source
from m4_archive import CACHE, OUT


def urn_tv(m,d):
    """Total variation of t observations under the two symmetric compositions."""
    if not (1<=d<=m and m%2==1 and d%2==1):
        raise ValueError('Need positive odd pool and imbalance')
    a,b = (m+d)//2,(m-d)//2
    j = np.arange(b,dtype=np.longdouble)
    # Chance of a tie after 2j draws. The two populations have identical tie probabilities.
    ratio = (a-j)*(b-j)/(j+1)**2 * ((2*j+2)*(2*j+1))/((m-2*j)*(m-2*j-1))
    ties = np.r_[np.longdouble(1),np.cumprod(ratio)]
    odd = 2*np.arange(b+1)+1
    increment = np.zeros(m+1,dtype=np.longdouble)
    increment[odd] = d*ties/(m-odd+1)
    tv = np.cumsum(increment)
    if abs(tv[-1]-1)>1e-10:
        raise ArithmeticError('Bayes advantage failed to reach one at census')
    return np.minimum(1,tv)


def urn_bounds(m,d):
    tv = urn_tv(m,d)
    # Increase TV before evaluating the lower bounds, including threshold decisions.
    upper = np.minimum(1,tv+1e-10)
    tail = np.maximum(0,1-upper[:-1]-.10)
    half = np.flatnonzero(tail>.5)
    return dict(pool_rows=m,imbalance=d,mean_reads_lower=float(tail.sum()),
                median_reads_lower=int(1+half[-1]) if len(half) else 0,
                smallest_fixed_budget_at_5_percent=int(np.flatnonzero((1-upper)/2<=.05)[0]),
                probability_all_pool_rows_lower=float(tail[-1]))


def m3_inputs(a,b):
    records,_ = read_source('M3')
    tables,_ = read_source('M3Forecast')
    series = sorted(records.values(),key=lambda r:r['sn'].item())
    names = [r['sn'].item() for r in series]
    h = np.array([len(r['xx']) for r in series])
    mask = np.arange(18)<h[:,None]
    p,q = (tables[name].reindex(names).to_numpy(float)[mask] for name in (a,b))
    truth = np.concatenate([r['xx'] for r in series])
    # Freeze zero-forecast coordinates at a point with equal scores, since the
    # Canberra loss with a zero forecast is discontinuous at outcome zero.
    fixed = (p==0)|(q==0)
    neutral = -np.sign(p+q)
    low_reply = np.where(fixed,neutral,q)
    high_reply = np.where(fixed,neutral,p)
    return h,h.astype(float),np.column_stack((p,p,q,q)),low_reply,high_reply,truth


def m4_inputs(a,b):
    meta = pd.read_csv(CACHE/'series.csv',index_col=0)
    h = meta.Horizon.to_numpy()
    p,u = np.load(CACHE/f'{a}.npy')
    q,v = np.load(CACHE/f'{b}.npy')
    forecasts = np.column_stack((p,u,q,v))
    def score(y,l,u):
        return u-l+40*(np.maximum(0,l-y)+np.maximum(0,y-u))
    gaps = np.stack([score(y,q,v)-score(y,p,u) for y in forecasts.T],axis=1)
    ix = np.arange(len(p))
    return (h,h*meta.scale.to_numpy(),forecasts,forecasts[ix,gaps.argmin(axis=1)],
            forecasts[ix,gaps.argmax(axis=1)],np.load(CACHE/'outcomes.npy'))


@njit
def score_at(y,f,point):
    a,u,b,v = f
    if point:
        den1,den2 = abs(a)+abs(y),abs(b)+abs(y)
        return ((200*abs(b-y)/den2 if den2 else 0.)-(200*abs(a-y)/den1 if den1 else 0.))
    return (v-b+40*(max(0.,b-y)+max(0.,y-v)))-(u-a+40*(max(0.,a-y)+max(0.,y-u)))


@njit
def margins(h,denom,f,y,point):
    start = 0
    gaps = np.zeros(len(h))
    for i in range(len(h)):
        for j in range(start,start+h[i]):
            gaps[i] += score_at(y[j],f[j],point)
        gaps[i] /= denom[i]
        start += h[i]
    return gaps


@njit
def realize(h,denom,f,low,high,target,point):
    """Bracket each continuous series difference. Global monotonicity is unnecessary."""
    start = 0
    out = np.empty_like(low)
    for i in range(len(h)):
        left,right = 0.,1.
        for iteration in range(56):
            t = (left+right)/2
            delta = 0.
            for j in range(start,start+h[i]):
                out[j] = (1-t)*low[j]+t*high[j]
                delta += score_at(out[j],f[j],point)
            if delta/denom[i] < target[i]:
                left = t
            else:
                right = t
        start += h[i]
    return out


def pool(capacity,step):
    selected = np.flatnonzero(capacity>=step)
    return selected[:len(selected)-(len(selected)%2==0)]


def witness(inputs,capacity,step,imbalance,point):
    h,denom,f,low,high,_ = inputs
    ids = pool(capacity,step)
    target = np.zeros(len(h))
    target[ids] = step
    errors = np.zeros(len(h))
    hashes = []
    for sign in (1,-1):
        reply = realize(h,denom,f,low,high,sign*target,point)
        actual = margins(h,denom,f,reply,point)
        errors = np.maximum(errors,abs(actual-sign*target))
        hashes.append(sha256(reply.astype('<f8').tobytes()).hexdigest())
    worst = float(np.sum(errors,dtype=np.longdouble))
    assert worst<imbalance*step/100
    return dict(pool=len(ids),numerically_realized_steps=2*len(h),max_error_per_row=float(errors.max()),
                worst_assignment_sum_error=worst,intended_absolute_sum=imbalance*step,
                positive_and_negative_native_reply_sha256=hashes)


def analyze(contest,pair):
    point = contest=='M3'
    inputs = (m3_inputs if point else m4_inputs)(*pair)
    h,denom,f,low,high,truth = inputs
    minimum,maximum,measured = [margins(h,denom,f,y,point) for y in (low,high,truth)]
    # Each series must admit a neutral response, including those outside each pool.
    assert (minimum<=0).all() and (maximum>=0).all()
    capacity = np.maximum(0,np.minimum(-minimum,maximum)-1e-9*(1+abs(minimum)+abs(maximum)))
    G = float(abs(np.sum(measured,dtype=np.longdouble)))
    def study(step,d):
        m = len(pool(capacity,step))
        if m<d:
            return None
        return dict(step=float(step),absolute_mean_gap=step*d/len(h),**urn_bounds(m,d))
    primary = [study(step,1) for step in (.001,.01,.1,1.,10.)]
    primary = [s for s in primary if s is not None]
    candidates = {1}|{2**j+1 for j in range(1,int(np.ceil(np.log2(len(h))))+1)}
    for quantile in (.01,.05,.10,.25,.50,.75,.90,.95,.99):
        cap = np.quantile(capacity[capacity>0],quantile)
        d = int(np.floor(G/cap))+1
        candidates.add(d if d%2 else d+1)
    matched = [study(G/d,d) for d in sorted(candidates) if d<=len(h)]
    matched = [s for s in matched if s is not None]
    strongest = max(matched,key=lambda s:s['mean_reads_lower'])
    base = next(s for s in primary if s['step']==.01)
    for record in (base,strongest):
        record['witness'] = witness(inputs,capacity,record['step'],record['imbalance'],point)
    m = base['pool_rows']
    base['explicit_binary_mean_upper'] = .9*((m+1)/2)*(m+1)/((m+1)/2+1)
    if point:
        reads = json.loads((OUT/'m3_transfer.json').read_text())['public_order']['ranking']['series']
        k = len(json.loads((OUT/'m3_transfer.json').read_text())['scores'])
    else:
        menu = json.loads((OUT/'m4_verification.json').read_text())['menus']['entrants']
        reads = menu['policies']['span']['ranking']['series']
        k = len(menu['scores'])
    return dict(pair=pair,archive_rows=len(h),actual_absolute_mean_gap=G/len(h),
                fixed_steps=primary,matched_gap_families=matched,strongest_matched_imbalance=strongest['imbalance'],
                risk_only_public_baseline=dict(exact_price=reads,mean_series=.95*reads,median_series=reads,
                    guess_probability=.05,error=.05*(1-1/math.factorial(k))))


def main():
    locks = {'M3':['RBF','DAMPEN'],'M4':['030','239']}
    observed = json.loads((OUT/'leaderboard_cuts.json').read_text())
    report = {}
    for contest,pair in locks.items():
        assert ' / '.join(pair)==observed[contest]['methods']['span_direct']['most_frequent_last_edges'][0][0]
        data = analyze(contest,pair)
        report[contest] = data
        print(contest,'near-tie',[(r['pool_rows'],r['mean_reads_lower'],r['median_reads_lower'])
                                for r in data['fixed_steps'] if r['step']==.01], 'matched',
              [(r['pool_rows'],r['mean_reads_lower'],r['median_reads_lower']) for r in data['matched_gap_families']
               if r['imbalance']==data['strongest_matched_imbalance']],flush=True)
    (OUT/'leaderboard_limits.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
