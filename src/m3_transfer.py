"""Recover the Mcomp point forecasts and test transfer of finite-archive adjudication."""
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.request import urlopen
import warnings

import numpy as np
import pandas as pd

from m4_risk import Archive, links, RISKS, trial
from m4_risk_discovery import discovery
from m4_risk_prices import distinct, draw_budget, layout, lower_for_pair
from m4_verification import price, run_order, total, write_csv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/icml'
REVISION = 'a78d634427d5133fe0aaf04b5df7fcb96b9997bb'
OBJECTS = {'M3':('a56239cf202ab8a637fc40c9da895f3a0391cb67',727389),
           'M3Forecast':('d24a3044389ebc7e23d785081ad8670e0bb61d6b',3070031)}


def source(name):
    expected,size = OBJECTS[name]
    dest = ROOT/'data/m3_competition'/f'{name}.rda'
    if dest.exists():
        raw = dest.read_bytes()
    else:
        url = f'https://raw.githubusercontent.com/robjhyndman/Mcomp/{REVISION}/data/{name}.rda'
        with urlopen(url,timeout=60) as response:
            raw = response.read()
    if len(raw)!=size or sha1(f'blob {size}\0'.encode()+raw).hexdigest()!=expected:
        raise ValueError(f'M3 source mismatch: {name}')
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(raw)
    return dest,sha256(raw).hexdigest()


def read_source(name):
    import rdata
    path,digest = source(name)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Missing constructor for R class.*',category=UserWarning)
        return rdata.read_rda(path)[name],digest


def metric(x,y):
    denominator = np.abs(x)+np.abs(y)
    return np.divide(200*np.abs(x-y),denominator,out=np.zeros_like(denominator,dtype=float),where=denominator!=0)


def panel():
    records,truth_hash = read_source('M3')
    forecasts,forecast_hash = read_source('M3Forecast')
    by_id = {entry['sn'].item():entry for entry in records.values()}
    series = sorted(by_id)
    h = np.array([int(by_id[s]['h'].item()) for s in series])
    y = np.concatenate([np.asarray(by_id[s]['xx']) for s in series])
    assert len(series)==3003 and len(y)==sum(h) and np.isfinite(y).all()
    mask = np.arange(18)<h[:,None]
    names, all_values, missing, aliases = [],[],{},{}
    for name,frame in sorted(forecasts.items()):
        if frame.index.has_duplicates or set(frame.index)-set(series):
            raise ValueError('Unmatchable M3 series names')
        values = frame.reindex(index=series,columns=[f'V{j}' for j in range(1,19)]).to_numpy(dtype=float)[mask]
        count = int((~np.isfinite(values)).sum())
        if count:
            missing[name] = count
            continue
        duplicate = next((i for i,f in enumerate(all_values) if np.array_equal(f,values)),None)
        if duplicate is not None:
            aliases[name] = names[duplicate]
            continue
        names.append(name)
        all_values.append(values)
    f = np.column_stack(all_values)
    ix = np.r_[0,h.cumsum()[:-1]]
    scores = np.add.reduceat(metric(f,y[:,None]),ix,axis=0)/h[:,None]
    floor = np.empty((len(h),len(names),len(names)))
    for j in range(len(names)):
        floor[:,j,:] = -np.add.reduceat(metric(f,f[:,[j]]),ix,axis=0)/h[:,None]
    data = Archive(names,h,floor,np.full(len(h),1e-8),scores,-floor.min(axis=(1,2)))
    info = dict(revision=REVISION,source_sha256={'M3':truth_hash,'M3Forecast':forecast_hash},
                source_license='Mcomp GPL-3',records=len(h),targets=len(y),archive_methods=len(forecasts),
                incomplete_required_predictions=missing,identical_forecasts=aliases,
                negative_forecasts=int((f<0).sum()),nonpositive_outcomes=int((y<=0).sum()))
    return data,series,info


def ledger(data,rank,task):
    a,b = links(rank,task)
    observed = data.scores[:,b]-data.scores[:,a]
    gap = np.asarray(total(observed),float)
    damage = observed-data.floor[:,a,b]
    err = 4*data.pad.sum()+1e-10*abs(observed).sum(axis=0)
    w,_ = layout(np.maximum(0,damage+4*data.pad[:,None]),gap-err)
    result = (distinct(w/w.sum(),draw_budget(1/(w.sum()*(1+1e-10)),.05),data.horizon)
              if w.sum()>0 else dict(draws=0,mean_series=0.,mean_targets=0.))
    for key,is_honest in [('general_lower',False),('honest_lower',True)]:
        bound = [lower_for_pair(np.maximum(0,damage[:,j]-4*data.pad),gap[j]+err[j],.05,is_honest)
                 for j in range(len(a))]
        j = np.argmax(bound)
        result[key] = float(bound[j])
        result[key+'_pair'] = [data.names[a[j]],data.names[b[j]]]
    return result


def main():
    data,series,report = panel()
    n = len(series)
    rank = np.argsort(total(data.scores),kind='stable')
    report['scores'] = {data.names[j]:float(data.scores[:,j].mean()) for j in rank}
    tol = 1e-9+1e-10*total(abs(data.floor))
    order = np.lexsort((np.arange(n),-data.span))
    report['public_order'] = run_order(order,data.floor,tol,data.names,data.horizon,lambda i:data.scores[i])
    certs = pd.DataFrame(dict(series=series))
    report['cover'] = {}
    report['ledger'] = {}
    for task in ('winner','ranking'):
        a,b = links(rank,task)
        floor = data.floor[:,a,b]
        gain = data.scores[:,b]-data.scores[:,a]-floor
        selected,cert = price(gain,np.asarray(total(floor),float),np.asarray(tol[a,b],float))
        certs[task]=selected.astype(int)
        report['cover'][task]=cert
        report['ledger'][task]=ledger(data,rank,task)
    write_csv(OUT/'m3_transfer_certificates.csv.gz',certs)
    # Comparison table from the package author's vignette uses these seven participants.
    comparisons = {'THETA':12.76,'ForecastPro':13.06,'ForcX':13.09,'B-J auto':13.72,
                   'AutoBox2':13.82,'AutoBox1':15.20,'AutoBox3':15.46}
    report['vignette_checks'] = {name:dict(published_recalculation=ref,
        recomputed=report['scores'].get(name)) for name,ref in comparisons.items()}
    assert all(x['recomputed'] is not None and abs(x['recomputed']-x['published_recalculation'])<=.00501
               for x in report['vignette_checks'].values())
    trials = []
    size = int(np.ceil(n*.01024))
    for seed in range(2026120600,2026120664):
        for policy in ('shared','span','uniform'):
            for row in trial(data,rank,('winner',seed,policy),size):
                if row['alpha']==.05:
                    trials.append(dict(task='winner',method=policy,seed=seed,series=row['series'],targets=row['targets'],
                                       pilot_correct=row['pilot_correct'],correct=row['correct'],pre_census=row['series']<n))
        if seed<2026120632:
            for row in discovery(data,rank,seed):
                if row['task']=='ranking' and row['method']=='neighbors' and row['alpha']==.05:
                    trials.append(dict(task='ranking',method='discovery',seed=seed,series=row['series'],targets=row['targets'],
                                       pilot_correct=None,correct=row['correct'],pre_census=row['pre_census']))
    df = pd.DataFrame(trials)
    write_csv(OUT/'m3_transfer_trials.csv.gz',df)
    report['pilot'] = size
    report['risk'] = {method:dict(replicates=len(g),wrong=int((~g.correct).sum()),pre_census=int(g.pre_census.sum()),
                     pilot_correct=(int(g.pilot_correct.sum()) if method!='discovery' else None),mean_series=float(g.series.mean()),
                     median_series=float(g.series.median()),min_series=int(g.series.min()),max_series=int(g.series.max()),
                     mean_targets=float(g.targets.mean())) for method,g in df.groupby('method')}
    mu = report['risk']['shared']['mean_series']
    lo,hi = (report['cover']['winner'][k] for k in ('lower','upper'))
    report['primary_gate'] = 'met' if 2*mu<lo else ('failed' if 2*mu>=hi else 'undetermined within price interval')
    (OUT/'m3_transfer.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['scores'],report['risk'],report['primary_gate'],flush=True)


if __name__=='__main__':
    main()
