"""Alternative-archive lower prices and audits of a separately committed score ledger."""
import argparse
import json
import math

import numpy as np
from scipy.special import gammaln

from m4_archive import OUT, prepare
from m4_risk import RISKS, archive, links


def log_choose(n,k):
    return gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)


def miss(m,k,s):
    if s>m-k:
        return 0.
    return min(1.,float(np.exp(log_choose(m-s,k)-log_choose(m,k))))


def pool_bound(size,need,risk,complete):
    """Invert the convex linear interpolation of the k-subset miss probabilities."""
    if need>size:
        return 0.
    p=1. if complete else 1-risk
    level=risk/p+1e-8  # outward rounding, including the logarithmic binomial evaluation
    lo,hi=0,size
    while hi-lo>1:
        mid=(lo+hi)//2
        if miss(size,need,mid)>level:
            lo=mid
        else:
            hi=mid
    m0,m1=miss(size,need,lo),miss(size,need,hi)
    return p*(lo+min(1.,max(0.,(m0-level)/(m0-m1))))


def lower_for_pair(damage,gap,risk,complete):
    values=np.sort(damage)[::-1]
    values=values[values>0]
    singles=int(np.sum(values>gap))
    blocks=singles*pool_bound(1,1,risk,complete)
    other=values[singles:]
    start=0
    for end in [2**j for j in range(len(other).bit_length())]+[len(other)]:
        if end<=start:
            continue
        k=math.floor(gap/other[end-1])+1
        blocks+=pool_bound(end-start,k,risk,complete)
        start=end
    prefix=0.
    for end in [2**j for j in range(len(values).bit_length())]+[len(values)]:
        if end:
            k=math.floor(gap/values[end-1])+1
            prefix=max(prefix,pool_bound(end,k,risk,complete))
    return max(blocks,prefix)


def draw_budget(min_mass,risk):
    if min_mass>=1:
        return 1
    return int(math.ceil(math.log(risk)/math.log1p(-min_mass)))


def distinct(probability,draws,horizons):
    got=-np.expm1(draws*np.log1p(-np.minimum(probability,1-1e-16)))
    got[probability==1]=1
    return dict(draws=draws,mean_series=float(got.sum()),mean_targets=float(got@horizons))


def layout(damage_hi,gap_lo):
    # Scaling each positive-weight cover to one proves that any outcome-changing
    # discrepancy set has sampling probability at least 1 / total weight.
    if np.any(gap_lo<=0):
        raise ValueError('A reported strict decision must have positive gaps')
    possible=damage_hi.sum(axis=0)>=gap_lo
    if not np.any(possible):
        return np.zeros(len(damage_hi)),len(damage_hi)+1
    damage_hi=damage_hi[:,possible]
    gap_lo=gap_lo[possible]
    weight=np.minimum(1,damage_hi/gap_lo).max(axis=1)
    minimum=[]
    for j in range(len(gap_lo)):
        sorted_damage=np.sort(damage_hi[:,j])[::-1]
        minimum.append(int(np.searchsorted(sorted_damage.cumsum(),gap_lo[j]))+1)
    return weight,min(minimum)


def audit(report, floor, pad, task, risk, rng, read):
    """Recompute the claimed decision, then check it against purchased rows."""
    n = len(report)
    def requested(rank):
        return rank[:1] if task=='winner' else rank
    candidate = np.argsort(report.sum(axis=0,dtype=np.longdouble),kind='stable')
    left,right = links(candidate,task)
    gaps = report[:,right]-report[:,left]
    margin = gaps.sum(axis=0,dtype=np.longdouble) - 4*pad.sum() - 1e-10*np.abs(gaps).sum(axis=0)
    observed = {}
    if np.all(margin>0):
        damage = np.maximum(0,gaps-floor[:,left,right]+4*pad[:,None])
        weights,_ = layout(damage,np.asarray(margin,float))
        mass = weights.sum()
        if mass == 0:
            return requested(candidate), 0, False
        draws = draw_budget(1/(mass*(1+1e-10)),risk)
        for i in rng.choice(n,size=draws,p=weights/mass):
            if i in observed:
                continue
            actual = np.asarray(read(i))
            observed[i] = actual
            if not np.array_equal(actual[right]-actual[left],gaps[i]):
                break
        else:
            return requested(candidate), len(observed), False
    for j in range(n):
        if j not in observed:
            observed[j] = np.asarray(read(j))
    totals = np.sum([observed[j] for j in range(n)],axis=0,dtype=np.longdouble)
    return requested(np.argsort(totals,kind='stable')), n, True


def analyze():
    data=archive()
    rank=np.argsort(data.scores.sum(axis=0),kind='stable')
    report={}
    for task in ('winner','ranking'):
        left,right=links(rank,task)
        obs=data.scores[:,right]-data.scores[:,left]
        raw_floor=data.floor[:,left,right]
        gap=obs.sum(axis=0,dtype=np.longdouble).astype(float)
        # Account for rounding in the paid and attainable adversarial scores and their totals.
        gap_error=4*data.pad.sum()+1e-10*np.abs(obs).sum(axis=0)
        gain=obs-raw_floor
        upper=np.maximum(0,gain+4*data.pad[:,None])
        lower=np.maximum(0,gain-4*data.pad[:,None])
        w,k=layout(upper,gap-gap_error)
        rows=[]
        for alpha in RISKS:
            weighted=distinct(w/w.sum(),draw_budget(1/(w.sum()*(1+1e-10)),alpha),data.horizon)
            uniform=distinct(np.full(len(w),1/len(w)),draw_budget(k/len(w),alpha),data.horizon)
            bounds={}
            for complete in (False,True):
                prices=[lower_for_pair(lower[:,j],gap[j]+gap_error[j],alpha,complete) for j in range(len(left))]
                worst=int(np.argmax(prices))
                bounds['honest_always_correct' if complete else 'general']=dict(
                    mean_series_lower=float(prices[worst]),comparison=[data.names[left[worst]],data.names[right[worst]]])
            rows.append(dict(alpha=float(alpha),weighted=weighted,uniform=uniform,lower=bounds))
        report[task]=dict(total_weight=float(w.sum()),min_discrepancies=k,results=rows)
    (OUT/'m4_risk_prices.json').write_text(json.dumps(report,indent=2)+'\n')
    print({t:g['results'][1] for t,g in report.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',action='store_true')
    if not p.parse_args().prepared:
        prepare()
    analyze()
