"""Price the smallest zero-error certificate for each actual top-j membership."""
import json

import numpy as np
import pandas as pd

from m3_transfer import panel, read_source
from m4_archive import OUT
from m4_risk import archive
from m4_verification import price, total, write_csv


def cover(data,rank,j):
    n = len(data.horizon)
    a = np.repeat(rank[:j],len(rank)-j)
    b = np.tile(rank[j:],j)
    lo = data.floor[:,a,b]
    gain = data.scores[:,b]-data.scores[:,a]-lo
    base = np.asarray(total(lo),float)
    error = 4*data.pad.sum()+2e-11*np.abs(gain).sum(axis=0)
    singles = []
    for r in range(len(a)):
        cumulative = np.r_[0,np.cumsum(np.sort(np.maximum(0,gain[:,r]))[::-1],dtype=np.longdouble)]
        singles.append(int(np.searchsorted(cumulative,-base[r]-error[r])))
    active = [int(np.argmax(singles))]
    while True:
        selected,certificate = price(gain[:,active],base[active],error[active])
        margin = base+total(gain[selected])
        short = (margin-error)/np.maximum(1.,abs(base))
        if short.min()>0:
            break
        if np.all(short[np.setdiff1d(np.arange(len(a)),active)]>0):
            raise ArithmeticError('The subproblem returned an unverified purchase set')
        short[active] = np.inf
        active.append(int(short.argmin()))
    weights = [(data.names[a[i]],data.names[b[i]],float(v)) for i,v in zip(active,certificate['dual']) if v>0]
    return selected,dict(lower=certificate['lower'],upper=certificate['upper'],dual=weights,
                         examined_comparisons=len(active),required_comparisons=len(a),
                         most_expensive_single_pair_lower=max(singles),min_margin=float(margin.min()))


def main():
    records = {}
    for contest,loader in [('M3',lambda:panel()[0]),('M4',archive)]:
        data = loader()
        n,k = data.scores.shape
        rank = np.argsort(total(data.scores),kind='stable')
        if contest=='M4':
            from m4_archive import CACHE
            ids = pd.read_csv(CACHE/'series.csv',index_col=0).index.to_numpy()
        else:
            records_m3,_ = read_source('M3')
            ids = sorted(v['sn'].item() for v in records_m3.values())
        masks = pd.DataFrame({'series':ids})
        cuts = []
        for j in range(1,k):
            selected,record = cover(data,rank,j)
            cuts.append(dict(cut=j,**record))
            masks[f'top{j}'] = selected.astype(int)
            print(contest,j,record['lower'],record['upper'],record['examined_comparisons'],flush=True)
        write_csv(OUT/f'leaderboard_cut_masks_{contest.lower()}.csv.gz',masks)
        records[contest] = dict(order=[data.names[i] for i in rank],series=n,cuts=cuts)
    (OUT/'leaderboard_cut_prices.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    main()
