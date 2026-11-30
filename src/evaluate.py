"""Paired problem-level comparisons. Elapsed time and fine budgets are distinct clocks."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import rankdata
from study import save_json

TIME=.1
SOLVES=37
RANKS=['r0','r1','r2','r3']


def row_stats(row,scores,trace,method):
    chosen=method
    extra_n=0
    extra_low=0
    addition=0.
    if method in scores:
        s=scores[method]
        chosen=RANKS[s['index']]
        addition=s['seconds']-row['branch'][chosen]['setup']
        extra_n={'fine_paid':3,'linear':1}.get(method,0)
        extra_low=4 if method=='coarse_score' else 0
    if method=='hindsight':
        # Each endpoint gets its own pointwise optimum over identical continuations.
        per=[row_stats(row,scores,trace,n) for n in RANKS]
        return {k:(max(a[k] for a in per) if 'success' in k else min(a[k] for a in per)) for k in per[0]}
    b=row['branch'][chosen]
    n=b['n']+extra_n+1
    t=b['hit_s']+addition
    ok_time=b['hit'] and t<=TIME
    ok_solves=b['hit'] and n<=SOLVES
    # For anytime curves, all accepted mesh states use an independently calibrated
    # solver. Each reported target/final gets an actual independent solve.
    j=trace[chosen+'_J']
    valid=trace[chosen+'_valid']
    end_time=trace[chosen+'_t']+row['mesh_s']+b['setup']+addition
    out=dict(time=t if ok_time else TIME,count=n if ok_solves else SOLVES,
             success_time=float(ok_time),success_count=float(ok_solves),
             coarse=22 if chosen=='coarse' else extra_low)
    for k in [5,10,20,36]:
        eligible=(np.arange(len(j))+1+extra_n<=k)&valid
        out['gap_n'+str(k)]=float(min(j[eligible])/row['best']-1) if any(eligible) else None
    for ms in [25,50,75,100]:
        eligible=(end_time<=ms/1000)&valid
        out['gap_ms'+str(ms)]=float(min(j[eligible])/row['best']-1) if any(eligible) else None
    return out


def rows_for(split):
    scores=json.loads(Path('results/'+split+'_scores.json').read_text())
    metrics={}
    for key,sc in scores.items():
        path=Path('runs')/split/key
        row=json.loads(path.with_suffix('.json').read_text())
        with np.load(path.with_suffix('.npz')) as trace:
            names=['r0','coarse','uniform',*sc,'hindsight']
            # Hindsight gap may have no feasible observation this early.
            vals={n:row_stats(row,sc,trace,n) for n in names if n!='hindsight'}
            group=[row_stats(row,sc,trace,n) for n in RANKS]
            oracle={}
            for k in group[0]:
                eligible=[a[k] for a in group if a[k] is not None]
                oracle[k]=(max(eligible) if 'success' in k else min(eligible)) if eligible else None
            vals['hindsight']=oracle
        metrics[key]=vals
    return metrics


def boot_stats(metrics,keys,method):
    n=len(keys)
    idx=np.random.default_rng(711).integers(n,size=(10000,n))
    out={}
    for endpoint in ['time','count','success_time','success_count']:
        a=np.array([metrics[k][method][endpoint] for k in keys])
        b=np.array([metrics[k]['r0'][endpoint] for k in keys])
        if endpoint.startswith('success'):
            samples=(a-b)[idx].mean(axis=1)
            effect=a.mean()-b.mean()
        else:
            samples=1-a[idx].mean(axis=1)/b[idx].mean(axis=1)
            effect=1-a.mean()/b.mean()
        out[endpoint]=dict(mean=float(a.mean()),effect=effect,ci=np.quantile(samples,[.025,.975]).tolist())
    return out


def main(split):
    metrics=rows_for(split)
    keys=list(metrics)
    names=list(metrics[keys[0]])
    stats={n:boot_stats(metrics,keys,n) for n in names}
    if split=='select':
        kinds=['linear','coarse_score','scalar0','forward0','response0','hermite0','fine_paid']
        winner=min(kinds,key=lambda n:(stats[n]['time']['mean'],-stats[n]['success_time']['mean']))
        save_json('configs/selection.json',dict(winner=winner,scores={n:stats[n]['time']['mean'] for n in kinds}))
    save_json('results/'+split+'_endpoints.json',metrics)
    save_json('results/'+split+'_summary.json',stats)
    for n in ['r0','coarse','uniform','fine_free','fine_paid','hindsight','linear','coarse_score','scalar0','forward0','response0','hermite0','downstream']:
        print(n,[(k,round(d['mean'],4),np.round(d['ci'],3).tolist()) for k,d in stats[n].items()])


if __name__=='__main__':
    main(sys.argv[1])
