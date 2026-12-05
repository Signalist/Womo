"""Verify M3 prices, native scores and paid prefixes from the two pinned R objects."""
from itertools import combinations, product
import json
import math

import numpy as np
import pandas as pd

from m3_transfer import OUT, read_source
from m4_risk_check import signed_crossing


def distance(p,y):
    # On each half-line the Canberra distance is tanh(half the log separation).
    x,z = np.broadcast_arrays(p,y)
    values = np.full(x.shape,200.)
    both = (x*z)>0
    values[both] = 200*np.tanh(.5*np.abs(np.log(abs(x[both]))-np.log(abs(z[both]))))
    values[(x==0)&(z==0)] = 0
    return values


def verify():
    report = json.loads((OUT/'m3_transfer.json').read_text())
    cert = pd.read_csv(OUT/'m3_transfer_certificates.csv.gz')
    trials = pd.read_csv(OUT/'m3_transfer_trials.csv.gz')
    records,_ = read_source('M3')
    tables,_ = read_source('M3Forecast')
    series = sorted(records,key=lambda s:records[s]['sn'].item())
    labels = [records[s]['sn'].item() for s in series]
    h = np.array([len(records[s]['xx']) for s in series])
    assert labels==cert.series.tolist()
    valid = np.arange(18)<h[:,None]
    complete = []
    for method,table in sorted(tables.items()):
        values = table.reindex(labels).to_numpy(dtype=float)[valid]
        missing = int((~np.isfinite(values)).sum())
        if missing:
            assert report['incomplete_required_predictions'][method]==missing
        else:
            complete.append(method)
    assert sorted(report['scores'])==complete and not report['identical_forecasts']
    f = np.stack([tables[m].reindex(labels).to_numpy(dtype=float) for m in complete],axis=-1)
    n,k = len(h),len(complete)
    radius = np.empty((n,k,k))
    readings = [np.asarray(records[s]['xx']) for s in series]
    def read(i):
        return distance(f[i,:h[i]],readings[i][:,None]).mean(axis=0)
    score = np.array([read(i) for i in range(n)])
    # At y equal to either forecast one score vanishes; both signed endpoints
    # of every pair bound are attained on an admissible vector of native replies.
    for i in range(n):
        pred = f[i,:h[i]]
        radius[i] = distance(pred[:,:,None],pred[:,None,:]).mean(axis=0)
    signed_toys = (-3.,-1.,0.,1.,2.)
    for a,b,c in product(signed_toys,repeat=3):
        diff = distance(b,c)-distance(a,c)
        assert abs(diff)<=distance(a,b)+1e-12
        assert abs(distance(a,b)-(200*abs(a-b)/(abs(a)+abs(b)) if a or b else 0))<1e-12
    rank = np.argsort(score.sum(axis=0),kind='stable')
    assert [complete[j] for j in rank]==list(report['scores'])
    assert max(abs(score[:,j].mean()-report['scores'][m]) for j,m in enumerate(complete))<1e-10
    price_proofs = {}
    span = radius.max(axis=(1,2))
    order = np.lexsort((np.arange(n),-span))
    for task in ('winner','ranking'):
        a = np.repeat(rank[:1],k-1) if task=='winner' else rank[:-1]
        b = rank[1:]
        sep = radius[:,a,b]
        gain = score[:,b]-score[:,a]+sep
        required = sep.sum(axis=0,dtype=np.longdouble)
        assert gain.min()>-1e-9
        ref = report['cover'][task]
        dual = np.asarray(ref['dual'],dtype=np.longdouble)
        assert (dual>=0).all()
        dual_value = required@dual-np.maximum(0,gain.astype(np.longdouble)@dual-1).sum()
        picked = cert[task].to_numpy(dtype=bool)
        assert np.all(gain[picked].sum(axis=0,dtype=np.longdouble)>required+1e-7)
        assert picked.sum()==ref['upper'] and math.ceil(dual_value-2e-5)==ref['lower']
        state = gain[order].cumsum(axis=0)-required
        depth = 1+int(np.flatnonzero(np.all(state>1e-7,axis=1))[0])
        assert depth==report['public_order'][task]['series']
        price_proofs[task] = dict(dual_lower=ref['lower'],feasible_upper=int(picked.sum()),public_prefix=depth)
        observed = score[:,b]-score[:,a]
        gap = observed.sum(axis=0,dtype=np.longdouble)-4e-8*n-1e-10*abs(observed).sum(axis=0)
        over = np.maximum(0,gain+4e-8)
        w = np.minimum(1,over/gap).max(axis=1)
        draws = math.ceil(math.log(.05)/math.log1p(-1/(w.sum()*(1+1e-10))))
        expected = -np.expm1(draws*np.log1p(-w/w.sum())).sum()
        ledger = report['ledger'][task]
        assert draws==ledger['draws'] and abs(expected-ledger['mean_series'])<1e-6
    logs = []
    # Replay one successful nominee, one failed nominee and the first no-pilot full ranking.
    shared = trials[trials.method=='shared']
    jobs = [shared[shared.pilot_correct==flag].iloc[0] for flag in (True,False)]
    jobs.append(trials[trials.method=='discovery'].iloc[0])
    new_trials = pd.read_csv(OUT/'m3_nomination_trials.csv.gz')
    extra = new_trials[new_trials.method=='discovery'].iloc[0].copy()
    extra['task'],extra['pre_census'] = 'winner',extra.series<n
    jobs.append(extra)
    for row in jobs:
        rng = np.random.default_rng(row.seed)
        found = row.method=='discovery'
        pilot = np.array([],int) if found else rng.permutation(n)[:report['pilot']]
        initial = np.array([read(i) for i in pilot]).reshape((-1,k))
        nominee = initial.sum(axis=0).argmin()
        pairs = list(combinations(range(k),2)) if found else [(nominee,b) for b in range(k) if b!=nominee]
        keep = np.ones(n,bool); keep[pilot]=False
        rest = np.flatnonzero(keep)
        if found:
            weights = span[rest]/span[rest].sum()
        else:
            a,b = np.array(pairs).T
            widths = 2*radius[rest[:,None],a,b]+4e-8
            weights = (widths/widths.sum(axis=0)).max(axis=1)
        weights += 1e-6/len(rest)
        j = np.argsort(rng.exponential(size=len(rest))/weights,kind='stable')
        ids,w = rest[j],weights[j]
        limit = int(row.series)-len(pilot)
        prefix = np.array([read(i) for i in ids[:limit]])
        assert int(h[pilot].sum()+h[ids[:limit]].sum())==row.targets
        times = np.full((k,k),limit+1)
        for a,b in pairs:
            rad = radius[ids,a,b]+2e-8
            for x,y in ([(a,b),(b,a)] if found else [(a,b)]):
                init = (initial[:,y]-initial[:,x]).sum()-1e-8*len(pilot)
                times[x,y] = signed_crossing(-rad,rad,init,w,prefix[:,y]-prefix[:,x],
                                             np.full(limit,1e-8),.05/(k-1) if found else .05)
            if found:
                ab,ba = times[a,b],times[b,a]
                if ab>=ba: times[a,b]=limit+1
                if ba>=ab: times[b,a]=limit+1
        if found:
            wins = (times<=limit).sum(axis=1)
            if row.task=='ranking':
                assert np.array_equal(np.argsort(-wins),rank)
                cutoff = times[rank[:,None],rank][np.triu_indices(k,1)].max()
            else:
                assert wins[rank[0]]==k-1
                cutoff = times[rank[0],rank[1:]].max()
        else:
            cutoff = times[nominee,np.arange(k)!=nominee].max()
        if row.pre_census:
            assert cutoff==limit
        else:
            assert cutoff>=limit and len(pilot)+limit==n
        logs.append(dict(task=row.task,seed=int(row.seed),series=int(row.series),targets=int(row.targets)))
    chosen = new_trials[new_trials.method=='any_exact'].iloc[0]
    rng = np.random.default_rng(chosen.seed)
    pilot = rng.permutation(n)[:report['pilot']]
    contender = np.array([read(i) for i in pilot]).sum(axis=0).argmin()
    rest = np.setdiff1d(np.arange(n),pilot)
    adversaries = np.arange(k)!=contender
    widths = 2*radius[rest,contender][:,adversaries]+4e-8
    weights = (widths/widths.sum(axis=0)).max(axis=1)+1e-6/len(rest)
    draws = np.argsort(rng.exponential(size=len(rest))/weights,kind='stable')
    schedule = np.r_[pilot,rest[draws]]
    depth = int(chosen.series)
    assert h[schedule[:depth]].sum()==chosen.targets
    a = rank[0]
    b = rank[1:]
    observed = np.array([read(i) for i in schedule[:depth]])
    guaranteed = (-radius[:,a,b].sum(axis=0)
                  + np.cumsum(observed[:,b]-observed[:,[a]]+radius[schedule[:depth],a][:,b],axis=0))
    reached = np.flatnonzero(np.all(guaranteed>1e-7,axis=1))
    nominated = new_trials[(new_trials.seed==chosen.seed)&(new_trials.method=='nomination')].iloc[0]
    assert depth==min(int(nominated.series),int(reached[0]+1) if len(reached) else n)
    assert bool(chosen.exact_first)==bool(len(reached) and reached[0]+1<=nominated.series)
    logs.append(dict(task='winner_any_exact',seed=int(chosen.seed),series=depth,targets=int(chosen.targets)))
    result = dict(series=n,scalars=int(h.sum()),complete_methods=k,metric_triplets=125,
                  attainable_series_pair_intervals=n*k*(k-1)//2,certificates=price_proofs,paid_replays=logs,
                  published_recalculated_scores_matched=len(report['vignette_checks']))
    (OUT/'m3_transfer_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    verify()
