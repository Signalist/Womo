"""Recompute all paired summaries from the immutable ticket records."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REGIMES = ('original','mild','zoned','mixed')


def avg(xs):
    return float(np.mean(list(xs)))


def cohort(rows):
    rng = np.random.default_rng(96777)
    strata = {}
    for i,r in enumerate(rows):
        strata.setdefault((r['family'].removesuffix('-worst'),r['regime']),[]).append(i)
    return np.concatenate([rng.choice(ids,(5000,len(ids)),replace=True)
                           for ids in strata.values()],axis=1)


def interval(est,draws):
    return [float(est),*map(float,np.percentile(draws,[2.5,97.5]))]


def gain(base,chosen,ix):
    base,chosen = np.array(base),np.array(chosen)
    return interval(1-chosen.mean()/base.mean(),1-chosen[ix].mean(1)/base[ix].mean(1))


def read(path,name,first,n):
    rows=json.loads((path/(name+'.json')).read_text())
    assert [r['seed'] for r in rows]==list(range(first,first+n))
    return rows


def fidelity(rows):
    out = {}
    for regime in REGIMES:
        subset=[r for r in rows if r['regime']==regime]
        methods=[r['checks'] for r in subset]
        assert all(x['yes']==(r['truth']<=r['target']) for r,m in zip(subset,methods) for x in m.values())
        out[regime]=dict(n=len(subset),curve={e:avg(r['curve'][e] for r in subset) for e in subset[0]['curve']},
            both_feasible=sum(r['curve']['0.1']<=144 for r in subset),
            cap_strict=sum(m['cap']['distortion']<m['pair']['distortion']-1e-12 for m in methods),
            methods={key:{metric:avg(m[key][metric] for m in methods)
                     for metric in ('values','bytes','distortion','nominal_inflation','factors')}
                     for key in ('full','pair','cap','tolerance','fixed_exact')})
    ix=cohort(rows)
    c=[r['checks']['cap']['distortion'] for r in rows]
    p=[r['checks']['pair']['distortion'] for r in rows]
    diff=np.array(p)-c
    out['paired_half_cap_absolute_reduction']=interval(diff.mean(),diff[ix].mean(1))
    return out


def economic(rows,stopped):
    ix=cohort(rows)
    out={}
    for link in ('native','paced'):
        def compare(batch,draws):
            data=[r['methods' if stopped else 'checks'] for r in batch]
            arms=['full','lossless','time']+(['tolerance'] if stopped and link=='paced' else [])
            val=lambda arm,key:np.array([m[link+'_'+arm][key] for m in data])
            summary={}
            for arm in arms:
                elapsed=val(arm,'seconds')
                row=dict(uncapped_ms=1000*elapsed.mean(),planning_ms=1000*val(arm,'planning').mean(),
                         bytes=val(arm,'bytes').mean(),fine=val(arm,'fine' if stopped else 'factors').mean(),
                         formats=dict(Counter(val(arm,'kind'))))
                if stopped:
                    ok=val(arm,'accepted')
                    row.update(capped_ms=1000*val(arm,'capped').mean(),hits_300=int(np.sum(ok&(elapsed<=.3))),
                               hits_8=int(np.sum(ok&(val(arm,'fine')<=8)&(val(arm,'coarse')<=512))),
                               accepted=int(ok.sum()))
                summary[arm]=row
            metric='capped' if stopped else 'seconds'
            f,a,t=[val(arm,metric) for arm in ('full','lossless','time')]
            oracle=np.minimum(f,a)
            regret=t-oracle
            summary['time_gain_vs_full']=gain(f,t,draws)
            summary['time_gain_vs_lossless']=gain(a,t,draws)
            summary['uncapped_gain_vs_full']=gain(val('full','seconds'),val('time','seconds'),draws)
            summary['oracle_regret_ms']=interval(1000*regret.mean(),1000*regret[draws].mean(1))
            rate=np.inf if link=='native' else .5*1024**2
            saving=(8*((1152 if stopped else 288)-val('lossless','values'))-
                    (val('lossless','setup_bytes')-8))/rate
            summary['sensitivity_compressed_estimate']={str(h):int(np.sum((saving-h/1000>val('lossless','planning'))&
                    (val('lossless','kind')!='full'))) for h in (0.,.5,2.)}
            return summary
        out[link]=compare(rows,ix)
        out[link]['by_regime']={}
        for regime in REGIMES:
            sub=[r for r in rows if r['regime']==regime]
            out[link]['by_regime'][regime]=compare(sub,cohort(sub))
    return out


def cost(rows,stopped):
    if stopped:
        coarse=sum(r['reference_coarse']+sum(x['coarse'] for x in r['methods'].values()) for r in rows)
        audit=sum(r['audit_fine'] for r in rows)
        fine=sum(sum(x['fine'] for x in r['methods'].values()) for r in rows)
        elapsed='elapsed'
    else:
        coarse=sum(r['proposer'] for r in rows)
        audit=sum(r['audit'] for r in rows)
        fine=sum(r['paid'] for r in rows)
        elapsed='wall'
    return dict(n=len(rows),coarse=coarse,paid_fine=fine,audit_fine=audit,
                cpu_seconds=sum(r['cpu'] for r in rows),wall_seconds=sum(r[elapsed] for r in rows))


def main(path):
    fixed=read(path,'fixed',96200,128)
    stopped=read(path,'stopped',96500,64)
    costbook=dict(fixed=cost(fixed,False),stopped=cost(stopped,True),
                  dev_fixed=cost(read(path,'dev_fixed',96000,4),False),
                  dev_stopped=cost(read(path,'dev_stopped',96004,1),True))
    for r in stopped:
        base=r['methods']['native_full']
        for m in r['methods'].values():
            assert m['step']==base['step'] and m['accepted']==base['accepted']
            assert m['distortion']>0 or m['visited']==base['visited']
    return dict(fidelity=fidelity(fixed),fixed=economic(fixed[:32],False),
                stopped=economic(stopped,True),cost=costbook)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=HERE)
    args=parser.parse_args()
    print(json.dumps(main(args.input),allow_nan=False,indent=2))
