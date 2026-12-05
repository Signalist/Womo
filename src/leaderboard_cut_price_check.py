"""Verify all membership prices from published point forecasts and interval breakpoints."""
import json
import math

from numba import njit
import numpy as np
import pandas as pd

from m3_transfer import read_source
from m3_transfer_check import distance
from m4_archive import OUT,CACHE
from m4_risk_check import public_padding
from m4_verification import Competition


@njit
def endpoint_bounds(low,high,offset,denom):
    """Enumerate every slope change of the two-hinge score difference."""
    k = low.shape[1]
    bound = np.zeros((len(denom),k,k))
    for i in range(len(denom)):
        for t in range(offset[i],offset[i+1]):
            for a in range(k):
                l,u = low[t,a],high[t,a]
                for b in range(a+1,k):
                    s,v = low[t,b],high[t,b]
                    lower,upper = np.inf,-np.inf
                    for y in (l,u,s,v):
                        ds = ((v-s+40*(max(0.,s-y)+max(0.,y-v)))-
                              (u-l+40*(max(0.,l-y)+max(0.,y-u))))
                        lower,upper = min(lower,ds),max(upper,ds)
                    bound[i,a,b] += lower
                    bound[i,b,a] -= upper
        bound[i] /= denom[i]
    return bound


def raw(contest):
    if contest=='M4':
        c = Competition()
        ids = np.array([i for i,name in enumerate(c.names) if name.isdigit()])
        bounds = endpoint_bounds(np.ascontiguousarray(c.low[:,ids]),np.ascontiguousarray(c.high[:,ids]),c.offset,c.denom)
        scores = np.array([c.read(j)[ids] for j in range(len(c.h))])
        return c.meta.index.tolist(),[c.names[i] for i in ids],bounds,scores,public_padding(c,ids)
    records,_ = read_source('M3')
    tables,_ = read_source('M3Forecast')
    rows = sorted(records.values(),key=lambda r:r['sn'].item())
    ids = [r['sn'].item() for r in rows]
    h = np.array([len(r['xx']) for r in rows])
    mask = np.arange(18)<h[:,None]
    names = [m for m,tab in sorted(tables.items()) if np.isfinite(tab.reindex(ids).to_numpy(float)[mask]).all()]
    f = np.stack([tables[name].reindex(ids).to_numpy(float) for name in names],axis=-1)
    floor = np.empty((len(h),len(names),len(names)))
    scores = np.empty((len(h),len(names)))
    for i,row in enumerate(rows):
        predictions = f[i,:h[i]]
        scores[i] = distance(predictions,np.asarray(row['xx'])[:,None]).mean(axis=0)
        floor[i] = -distance(predictions[:,:,None],predictions[:,None,:]).mean(axis=0)
    return ids,names,floor,scores,np.full(len(h),1e-8)


def check(contest,study):
    ids,names,floor,scores,pad = raw(contest)
    saved = pd.read_csv(OUT/f'leaderboard_cut_masks_{contest.lower()}.csv.gz')
    assert saved.series.tolist()==ids
    rank = np.argsort(scores.sum(axis=0,dtype=np.longdouble),kind='stable')
    assert study['order']==[names[j] for j in rank]
    info = []
    for record in study['cuts']:
        j = record['cut']
        mask = saved[f'top{j}'].to_numpy(bool)
        assert mask.sum()==record['upper']
        a = np.repeat(rank[:j],len(rank)-j)
        b = np.tile(rank[j:],j)
        lo = floor[:,a,b]
        diff = scores[:,b]-scores[:,a]
        base = lo.sum(axis=0,dtype=np.longdouble)
        gain = diff-lo
        tol = 4*pad.sum()+2e-11*abs(gain).sum(axis=0)
        margins = np.sum(np.where(mask[:,None],diff,lo),axis=0,dtype=np.longdouble)
        assert np.all(margins>tol)
        lookup = {(names[x],names[y]):i for i,(x,y) in enumerate(zip(a,b))}
        dual = np.zeros(len(a),dtype=np.longdouble)
        for x,y,v in record['dual']:
            assert v>=0
            dual[lookup[x,y]] = v
        active = dual>0
        cost = gain[:,active].astype(np.longdouble)@dual[active]
        lower = (-base-2*tol)@dual-np.maximum(cost-1,0).sum()-1e-7-1e-10*abs(cost).sum()
        assert math.ceil(lower)>=record['lower'] and math.ceil(lower)<=int(mask.sum())
        info.append(dict(cut=j,lower=math.ceil(lower),upper=int(mask.sum()),primal_slack=float(min(margins-tol)),
                         verified_cross_comparisons=len(a)))
    return info


def main():
    study = json.loads((OUT/'leaderboard_cut_prices.json').read_text())
    checked = {c:check(c,s) for c,s in study.items()}
    (OUT/'leaderboard_cut_price_check.json').write_text(json.dumps(checked,indent=2)+'\n')
    print({c:(len(v),sum(r['lower']==r['upper'] for r in v)) for c,v in checked.items()},flush=True)


if __name__=='__main__':
    main()
