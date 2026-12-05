"""Discover M4 decisions with simultaneous directional tests on one paid stream."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

from numba import njit
import numpy as np
import pandas as pd

from m4_archive import OUT, prepare
from m4_risk import archive, FIRST_SEED, RISKS, trial
from m4_verification import write_csv


@njit(nogil=True)
def stream_crossings(acquired, floor, pad, order, before, after, switch, levels):
    """First directions on the acquired prefix under up to two sampling designs."""
    n, entrants = len(order), floor.shape[1]
    limit = len(acquired)
    stops = np.full((len(levels), entrants, entrants), n + 1)
    remaining = np.cumsum(before[::-1])[::-1]
    if switch < n:
        remaining[switch:] = np.cumsum(after[switch:][::-1])[::-1]
    rates = np.array([2.**(-j) for j in range(1,10)])
    mid, radius, cap = np.empty(n), np.empty(n), np.empty(n)
    for a in range(entrants):
        for b in range(a + 1, entrants):
            cap_before = 0.
            cap_after = 0.
            for t in range(n - 1, -1, -1):
                i = order[t]
                mid[t] = (floor[i,a,b] - floor[i,b,a]) / 2
                radius[t] = 2 * pad[i] - (floor[i,a,b] + floor[i,b,a]) / 2
                cap_before = max(radius[t]/before[t],cap_before)
                if t >= switch:
                    cap_after = max(radius[t]/after[t],cap_after)
                    cap[t] = cap_after
                else:
                    cap[t] = cap_before
            center = mid.sum()
            width = radius.sum()
            guard = 1e-9 * (1 + np.abs(mid).sum() + width)
            paid_pad = 0.
            wealth = np.ones((2,9))
            open_level = np.ones(len(levels), dtype=np.bool_)
            for t in range(limit + 1):
                v0 = center - paid_pad
                v1 = -center - paid_pad
                w0 = wealth[0].sum() / 9
                w1 = wealth[1].sum() / 9
                for h in range(len(levels)):
                    if not open_level[h]:
                        continue
                    passed0 = v0 > width + guard or w0 * levels[h] > 1 + 1e-9
                    passed1 = v1 > width + guard or w1 * levels[h] > 1 + 1e-9
                    if passed0 or passed1:
                        open_level[h] = False
                        if passed0 != passed1:  # an ambiguous crossing requires a census
                            if passed0:
                                stops[h,a,b] = t
                            else:
                                stops[h,b,a] = t
                if t == limit or not np.any(open_level):
                    break
                i = order[t]
                residual = acquired[t,b] - acquired[t,a] - mid[t]
                inverse_q = remaining[t] / (before[t] if t<switch else after[t])
                for side in range(2):
                    v = v0 if side == 0 else v1
                    observed = residual if side == 0 else -residual
                    scale = max(1e-12, cap[t]*remaining[t] - v + 2*guard)
                    update = (v - guard + (observed - pad[i])*inverse_q) / scale
                    if update < -1.0000001:
                        raise ValueError('Paid residual outside its public bound')
                    for j in range(9):
                        wealth[side,j] *= 1 + rates[j]*update
                center += residual
                paid_pad += pad[i]
                width -= radius[t]
    return stops


def crossings(scores, floor, pad, order, weights, levels):
    return stream_crossings(scores[order],floor,pad,order,weights,weights,len(order),levels)


def stream(data, seed):
    n = len(data.horizon)
    weights = data.span/data.span.sum() + 1e-6/n
    clocks = np.random.default_rng(seed).exponential(size=n)
    order = np.argsort(clocks/weights, kind='stable')
    return order, weights[order]


def decisions(edges, n):
    wins = (edges <= n).sum(axis=1)
    rank = np.argsort(-wins, kind='stable')
    k = len(wins)
    winner = None
    full = None
    if wins[rank[0]] == k-1:
        top = rank[0]
        winner = (int(edges[top,np.arange(k)!=top].max()), rank[:1])
    if np.array_equal(wins[rank], np.arange(k-1,-1,-1)):
        times = edges[rank[:,None],rank][np.triu_indices(k,1)]
        full = (int(times.max()), rank)
    return winner, full


def discovery(data, truth, seed):
    n, k = data.scores.shape
    order, weights = stream(data, seed)
    levels = np.r_[RISKS/(k-1), RISKS/(k*(k-1)//2)]
    stops = crossings(data.scores, data.floor, data.pad, order, weights, levels)
    targets = np.r_[0, data.horizon[order].cumsum()]
    rows = []
    for j, edges in enumerate(stops):
        for task, result in zip(('winner','ranking'), decisions(edges,n), strict=True):
            reference = truth[:1] if task=='winner' else truth
            depth, output = (n, reference) if result is None else result
            rows.append(dict(task=task, seed=seed, method=('neighbors' if j<len(RISKS) else 'all_pairs'),
                             alpha=RISKS[j%len(RISKS)], pre_census=bool(depth<n),
                             correct=np.array_equal(output,reference), series=depth,
                             targets=int(targets[depth]), decision=' '.join(data.names[a] for a in output)))
    return rows


def main():
    data = archive()
    truth = np.argsort(data.scores.sum(axis=0),kind='stable')
    seeds = range(FIRST_SEED, FIRST_SEED+32)
    rows = discovery(data,truth,seeds[0])
    with ThreadPoolExecutor(max_workers=4) as pool:
        for items in pool.map(lambda s:discovery(data,truth,s),seeds[1:]):
            rows.extend(items)
        for items in pool.map(lambda s:trial(data,truth,('winner',s,'span')),range(FIRST_SEED,FIRST_SEED+64)):
            for item in items:
                rows.append(dict(task='winner', seed=item['seed'], method='pilot_span', alpha=item['alpha'],
                                 pre_census=item['series']<len(data.horizon), correct=item['correct'],
                                 series=item['series'], targets=item['targets'],
                                 decision=item['nominee'] if item['confirmed'] else data.names[truth[0]]))
    frame = pd.DataFrame(rows)
    write_csv(OUT/'m4_risk_discovery_trials.csv.gz',frame)
    summary = []
    for (task,method,risk),g in frame.groupby(['task','method','alpha'],sort=False):
        summary.append(dict(task=task,method=method,alpha=float(risk),seeds=len(g),wrong=int((~g.correct).sum()),
                            pre_census=int(g.pre_census.sum()),mean_series=float(g.series.mean()),
                            median_series=float(g.series.median()),min_series=int(g.series.min()),
                            max_series=int(g.series.max()),mean_targets=float(g.targets.mean())))
    fixed = pd.read_csv(OUT/'m4_risk_trials.csv.gz')
    combined = pd.concat([fixed,frame],ignore_index=True)
    paired = []
    for task,first,second in [('winner','shared','pilot_span'),('winner','shared','uniform'),
                              ('winner','neighbors','all_pairs'),('ranking','neighbors','all_pairs')]:
        wide = combined[(combined.task==task)&(combined.alpha==.05)].pivot(index='seed',columns='method',values='series')
        difference = (wide[second]-wide[first]).dropna().to_numpy()
        ix = np.random.default_rng(12345).integers(len(difference),size=(20000,len(difference)))
        ci = np.quantile(difference[ix].mean(axis=1),[.025,.975])
        paired.append(dict(task=task,first=first,second=second,paired_seeds=len(difference),
                           mean_saved=float(difference.mean()),first_cheaper=int((difference>0).sum()),
                           monte_carlo_percentile_interval=ci.tolist()))
    report = dict(summary=summary,paired=paired)
    (OUT/'m4_risk_discovery.json').write_text(json.dumps(report,indent=2)+'\n')
    print(paired,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepared',action='store_true')
    if not parser.parse_args().prepared:
        prepare()
    main()
