"""Risk-limited adjudication from sealed M4 forecasts and randomly purchased series."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json

from numba import njit
import numpy as np
import pandas as pd

from m4_archive import CACHE, OUT, prepare
from m4_verification import Competition, write_csv


RISKS=np.array([.10,.05,.01])
PILOT=1024
FIRST_SEED=2026120500


@dataclass
class Archive:
    names: list
    horizon: np.ndarray
    floor: np.ndarray
    pad: np.ndarray
    scores: np.ndarray
    span: np.ndarray


def archive():
    c=Competition()
    ids=[i for i,name in enumerate(c.names) if name.isdigit()]
    floor=np.ascontiguousarray(c.floor[:,ids][:,:,ids])
    # Outside the issued endpoint hull all scores acquire the same additive shift.
    # Clipping therefore preserves every score difference, even for unbounded targets.
    lo=np.minimum(c.low[:,ids].min(axis=1),c.high[:,ids].min(axis=1))
    hi=np.maximum(c.low[:,ids].max(axis=1),c.high[:,ids].max(axis=1))
    public_size=np.add.reduceat(1+np.maximum(abs(lo),abs(hi)),c.offset[:-1])/c.denom
    pad=1e-9*(1+public_size)
    y=np.clip(c.y,lo,hi)
    scores=np.empty((len(c.h),len(ids)))
    for k,j in enumerate(ids):
        l,u=c.low[:,j],c.high[:,j]
        scores[:,k]=np.add.reduceat(u-l+40*(np.maximum(l-y,0)+np.maximum(y-u,0)),
                                    c.offset[:-1])/c.denom
    return Archive([c.names[j] for j in ids],c.h,floor,pad,scores,c.span(ids))


def links(rank,task):
    return (np.full(len(rank)-1,rank[0]) if task=='winner' else rank[:-1]),rank[1:]


def public_intervals(data,left,right):
    lower=data.floor[:,left,right]-2*data.pad[:,None]
    upper=-data.floor[:,right,left]+2*data.pad[:,None]
    assert np.all(upper>=lower)
    return lower,upper


def schedule(data,seed,task,method,pilot_size=PILOT):
    rng=np.random.default_rng(seed)
    pilot=rng.permutation(len(data.horizon))[:pilot_size]
    rank=np.argsort(data.scores[pilot].sum(axis=0),kind='stable')
    left,right=links(rank,task)
    lower,upper=public_intervals(data,left,right)
    rest=np.flatnonzero(~np.isin(np.arange(len(data.horizon)),pilot))
    widths=(upper-lower)[rest]
    if method=='shared':
        shares=widths/np.maximum(widths.sum(axis=0),1e-100)
        weights=shares.max(axis=1)+1e-6/len(rest)
    elif method=='span':
        span=data.span[rest]
        weights=span/span.sum()+1e-6/len(rest)
    else:
        weights=np.ones(len(rest))
    # Sorting independent exponential clocks realizes successive sampling with
    # probabilities proportional to the remaining weights.
    order=np.argsort(rng.exponential(size=len(rest))/weights,kind='stable')
    return pilot,rank,left,right,rest[order],weights[order],lower,upper


@njit(nogil=True)
def stopping(scores,pad,left,right,pilot,order,weight,mid,radius):
    n,k=len(order),len(left)
    # Each envelope and remaining total uses forecasts, the paid set and the
    # query order only. These suffix maxima are independent of future scores.
    caps=np.zeros_like(radius)
    remaining=np.empty(n)
    for i in range(n-1,-1,-1):
        remaining[i]=weight[i]+(remaining[i+1] if i+1<n else 0.)
        for r in range(k):
            caps[i,r]=max(radius[i,r]/weight[i],caps[i+1,r] if i+1<n else 0.)
    center=mid.sum(axis=0)
    uncertainty=radius.sum(axis=0)
    guard=1e-9*(1+np.abs(mid).sum(axis=0)+uncertainty)
    for i in pilot:
        for r in range(k):
            center[r]+=scores[i,right[r]]-scores[i,left[r]]-pad[i]
    wealth=np.ones((k,9))
    passed=np.zeros((3,k),dtype=np.bool_)
    stops=np.full(3,n+len(pilot))
    confirmed=np.zeros(3,dtype=np.bool_)
    rates=np.array([2.**(-j) for j in range(1,10)])
    for i in range(n+1):
        for r in range(k):
            if center[r]-uncertainty[r]>guard[r]:
                passed[:,r]=True
        for a in range(3):
            if not confirmed[a] and np.all(passed[a]):
                stops[a]=len(pilot)+i
                confirmed[a]=True
        if np.all(confirmed) or i==n:
            break
        row=order[i]
        for r in range(k):
            diff=scores[row,right[r]]-scores[row,left[r]]-pad[row]
            residual=diff-mid[i,r]
            if not passed[2,r]:
                scale=max(1e-12,caps[i,r]*remaining[i]-center[r]+2*guard[r])
                innovation=(center[r]-guard[r]+residual*remaining[i]/weight[i])/scale
                if innovation < -1.0000001:
                    raise ValueError('A paid innovation exceeded its one-sided envelope')
                val=0.
                for j in range(9):
                    wealth[r,j]*=1+rates[j]*innovation
                    val+=wealth[r,j]
                for a in range(3):
                    if val*RISKS[a]>9*(1+1e-9):
                        passed[a,r]=True
            center[r]+=residual
            uncertainty[r]-=radius[i,r]
    return stops,confirmed


def trial(data,truth,job,pilot_size=PILOT):
    task,seed,method=job
    pilot,rank,left,right,order,w,lo,hi=schedule(data,seed,task,method,pilot_size)
    mid=np.ascontiguousarray(((lo+hi)/2)[order])
    rad=np.ascontiguousarray(((hi-lo)/2)[order])
    stops,confirmed=stopping(data.scores,data.pad,left,right,pilot,order,w,mid,rad)
    correct=bool(rank[0]==truth[0] if task=='winner' else np.array_equal(rank,truth))
    sequence=np.r_[pilot,order]
    targets=np.cumsum(data.horizon[sequence])
    return [dict(task=task,seed=seed,method=method,alpha=r,nominee=data.names[rank[0]],
                 pilot_order=' '.join(data.names[j] for j in rank),pilot_correct=correct,
                 confirmed=bool(accept),correct=bool(correct or not accept),
                 series=int(s),targets=int(targets[s-1]))
            for r,s,accept in zip(RISKS,stops,confirmed,strict=True)]


def main(prepared=False):
    if not prepared:
        prepare()
    data=archive()
    truth=np.argsort(data.scores.sum(axis=0),kind='stable')  # simulator scoring only
    jobs=[(task,FIRST_SEED+seed,method) for task,reps in [('winner',64),('ranking',32)]
          for seed in range(reps) for method in ('uniform','shared')]
    rows=trial(data,truth,jobs[0])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(lambda job:trial(data,truth,job),jobs[1:]):
            rows.extend(result)
    frame=pd.DataFrame(rows)
    write_csv(OUT/'m4_risk_trials.csv.gz',frame)
    summary=[]
    for (task,method,risk),g in frame.groupby(['task','method','alpha'],sort=False):
        summary.append(dict(task=task,method=method,alpha=float(risk),replicates=len(g),
                            pilot_correct=int(g.pilot_correct.sum()),confirmations=int(g.confirmed.sum()),
                            wrong=int((~g.correct).sum()),mean_series=float(g.series.mean()),
                            median_series=float(g.series.median()),min_series=int(g.series.min()),
                            max_series=int(g.series.max()),mean_targets=float(g.targets.mean())))
    primary=next(s for s in summary if (s['task'],s['method'],s['alpha'])==('winner','shared',.05))
    out=dict(archive='M4 interval submissions',pilot=PILOT,summary=summary,
             primary_gate=primary['mean_series']<85583/2 and primary['wrong']<=.05*64)
    (OUT/'m4_risk.json').write_text(json.dumps(out,indent=2)+'\n')
    print(primary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',action='store_true')
    main(p.parse_args().prepared)
