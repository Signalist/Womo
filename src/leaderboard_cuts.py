"""Release all directly certified rank boundaries on one risk-limited query stream."""
from concurrent.futures import ThreadPoolExecutor
import itertools
import json

from numba import njit
import numpy as np
import pandas as pd

from m3_transfer import panel
from m4_archive import OUT
from m4_risk import archive
from m4_risk_discovery import stream, stream_crossings
from m4_verification import write_csv


FIRST_SEED = 2060129400
BUDGETS = (.25,.50,.75,.90,.95)


@njit(nogil=True)
def release_events(edge, n, indirect):
    """Process first edge arrivals chronologically, before any later purchases."""
    k = len(edge)
    times = np.full(k-1,n+1)
    sets = np.zeros((k-1,k),dtype=np.bool_)
    for depth in np.unique(edge.flatten()):
        if depth>=n:
            break
        relation = edge<=depth
        if indirect:
            for v in range(k):
                for a in range(k):
                    if relation[a,v]:
                        relation[a] |= relation[v]
            if np.any(np.diag(relation)):
                break
        ordering = np.argsort(-relation.sum(axis=1))
        # Each absent forward comparison blocks precisely the intervening cuts.
        blocked = np.zeros(k,dtype=np.int64)
        for pos in range(k):
            for other in range(pos+1,k):
                if not relation[ordering[pos],ordering[other]]:
                    blocked[pos] += 1
                    blocked[other] -= 1
        unresolved = 0
        for j in range(k-1):
            unresolved += blocked[j]
            if unresolved==0 and times[j]>n:
                times[j] = depth
                for i in ordering[:j+1]:
                    sets[j,i] = True
    return times,sets


def new_proposal(data,rest,unknown):
    """Envelope of normalized widths for the pairs still open at halfway."""
    largest = np.zeros(len(rest))
    for a,b in zip(*np.where(np.triu(unknown,1))):
        width = 4*data.pad[rest]-data.floor[rest,a,b]-data.floor[rest,b,a]
        mass = width.sum()
        if mass>0:
            np.maximum(largest,width/mass,out=largest)
    return largest+1e-6/len(rest)


def acquire(data,seed):
    n,k = data.scores.shape
    half = n//2
    base,w = stream(data,seed)
    levels = np.array([.05/(k-1),.05/(k*(k-1)//2)])
    # The second phase only receives outcomes paid for in the first phase.
    prefix = stream_crossings(data.scores[base[:half]],data.floor,data.pad,base,w,w,n,levels[:1])[0]
    unknown = (prefix>n)&(prefix.T>n)
    pairs_open = int(np.triu(unknown,1).sum())
    original = stream_crossings(data.scores[base],data.floor,data.pad,base,w,w,n,levels)
    if not np.array_equal(original[0]<=half,prefix<=half):
        raise ValueError('First phase differs from the fixed stream')
    if not pairs_open:
        return base,original,base,original[0],pairs_open
    rest = np.sort(base[half:])
    proposal = new_proposal(data,rest,unknown)
    rng = np.random.default_rng(np.random.SeedSequence([seed,1]))
    permutation = np.argsort(rng.exponential(size=len(rest))/proposal,kind='stable')
    order = np.r_[base[:half],rest[permutation]]
    old_w = np.empty(n)
    old_w[base] = w
    switch_w = np.r_[w[:half],proposal[permutation]]
    adaptive = stream_crossings(data.scores[order],data.floor,data.pad,order,old_w[order],
                                switch_w,half,levels[:1])[0]
    if not np.array_equal(np.minimum(adaptive,half+1),np.minimum(prefix,half+1)):
        raise ValueError('Post-switch policy changed a pre-switch decision')
    return base,original,order,adaptive,pairs_open


def summarize_stream(data,truth,contest,seed,method,order,edge,indirect,n_open):
    n,k = data.scores.shape
    times,sets = release_events(edge,n,indirect)
    spent = np.r_[0,data.horizon[order].cumsum()]
    rows = []
    for j,depth in enumerate(times,1):
        census = depth>n
        depth = n if census else int(depth)
        returned = truth[:j] if census else np.flatnonzero(sets[j-1])
        names = sorted(data.names[i] for i in returned)
        rows.append(dict(archive=contest,seed=seed,method=method,cut=j,series=depth,
                         targets=int(spent[depth]),at_census=bool(census),membership=json.dumps(names),
                         correct=set(returned)==set(truth[:j])))
    finished = max(r['series'] for r in rows)
    critical = []
    if not indirect and finished<n:
        for a,b in zip(*np.where(edge==finished)):
            critical.append([data.names[a],data.names[b]])
    return rows,dict(archive=contest,seed=seed,method=method,pairs_open_half=n_open,full_series=finished,
                     full_targets=int(spent[finished]),last_edges=json.dumps(critical),
                     wrong_releases=sum(not r['correct'] for r in rows))


def run(data,truth,contest,seed):
    base,original,adaptive,updated,n_open = acquire(data,seed)
    designs = [('span_direct',base,original[0],False),('span_strict',base,original[1],False),
               ('span_paths',base,original[1],True),('unresolved',adaptive,updated,False)]
    rows,summary = [],[]
    for method,order,edge,indirect in designs:
        cuts,trial = summarize_stream(data,truth,contest,seed,method,order,edge,indirect,n_open)
        rows.extend(cuts)
        summary.append(trial)
    return rows,summary


def summarize(cuts,trials,contests):
    report = {}
    for contest,(n,k) in contests.items():
        data = cuts[cuts.archive==contest]
        study = trials[trials.archive==contest]
        stats = {}
        for policy,rows in data.groupby('method'):
            wide = rows.pivot(index='seed',columns='cut',values='series')
            ordered = np.sort(wide.to_numpy(),axis=1)
            obs = study[study.method==policy]
            pair_counts = {}
            for pairs in obs.last_edges.map(json.loads):
                for pair in pairs:
                    key = ' / '.join(pair)
                    pair_counts[key] = pair_counts.get(key,0)+1
            profile = {str(p):float((ordered<=np.floor(p*n)).mean()) for p in BUDGETS}
            stats[policy] = dict(mean_series_by_cut={int(j):float(mu) for j,mu in wide.mean().items()},
                mean_full=float(ordered[:,-1].mean()),mean_full_targets=float(obs.full_targets.mean()),
                mean_half_cuts=float(ordered[:,int(np.ceil(.5*(k-1)))-1].mean()),
                mean_ninety_percent_cuts=float(ordered[:,int(np.ceil(.9*(k-1)))-1].mean()),
                mean_fraction_boundaries_by_budget=profile,wrong_releases=int(obs.wrong_releases.sum()),
                streams_with_wrong_release=int((obs.wrong_releases>0).sum()),
                most_frequent_last_edges=sorted(pair_counts.items(),key=lambda item:(-item[1],item[0]))[:6])
        paired = study.pivot(index='seed',columns='method',values='full_series')
        comparisons = {}
        for method in ('span_paths','unresolved'):
            difference = (paired.span_direct-paired[method]).to_numpy()
            samples = np.random.default_rng(8173).choice(difference,size=(20000,len(difference)))
            comparisons[method] = dict(mean_saved=float(difference.mean()),cheaper=int((difference>0).sum()),
                                       paired_95_interval=np.quantile(samples.mean(axis=1),[.025,.975]).tolist())
        x = stats['unresolved']
        report[contest] = dict(series=n,entrants=k,repetitions=len(paired),methods=stats,
            mean_pairs_open_half=float(study[study.method=='unresolved'].pairs_open_half.mean()),
            paired_full_vs_span_direct=comparisons,
            full_below_95_percent=x['mean_full']<.95*n,
            three_quarters_cuts_by_three_quarters_archive=x['mean_fraction_boundaries_by_budget']['0.75']>=.75)
    return report


def main():
    cuts,trials,contests = [],[],{}
    for contest,loader in [('M3',lambda:panel()[0]),('M4',archive)]:
        data = loader()
        truth = np.argsort(data.scores.sum(axis=0),kind='stable')
        contests[contest] = data.scores.shape
        first = run(data,truth,contest,FIRST_SEED)
        cuts.extend(first[0])
        trials.extend(first[1])
        with ThreadPoolExecutor(max_workers=4) as pool:
            for rows,summary in pool.map(lambda s:run(data,truth,contest,s),range(FIRST_SEED+1,FIRST_SEED+32)):
                cuts.extend(rows)
                trials.extend(summary)
        print(contest,'complete',flush=True)
    frame,meta = pd.DataFrame(cuts),pd.DataFrame(trials)
    write_csv(OUT/'leaderboard_cuts.csv.gz',frame)
    write_csv(OUT/'leaderboard_cut_trials.csv.gz',meta)
    report = summarize(frame,meta,contests)
    (OUT/'leaderboard_cuts.json').write_text(json.dumps(report,indent=2)+'\n')
    for contest,record in report.items():
        print(contest,[(m,s['mean_full'],s['mean_half_cuts'],s['mean_fraction_boundaries_by_budget']['0.75'])
                       for m,s in record['methods'].items()],flush=True)


if __name__=='__main__':
    main()
