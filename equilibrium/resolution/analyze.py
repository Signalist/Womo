"""Paired, stratified summaries for spatial feedback and stopped design."""
import argparse
import json
from pathlib import Path
import numpy as np
from blocks import LEVELS, pivotal_count
from fixed import HERE


def draw(rows):
    groups=[(r['family'],r['k']) for r in rows]
    rng=np.random.default_rng(95777)
    parts=[]
    for g in sorted(set(groups)):
        ix=np.array([i for i,key in enumerate(groups) if key==g])
        parts.append(rng.choice(ix,size=(5000,len(ix))))
    return np.concatenate(parts,axis=1)


def interval(point,bootstrap):
    return [float(point),*map(float,np.quantile(bootstrap,[.025,.975]))]


def quantiles(vals):
    return [float(np.median(vals)),float(np.quantile(vals,.9)),float(np.max(vals))]


def fixed(rows):
    idx=draw(rows)
    tables={}
    for scheduler in ('prefix','upper'):
        results={}
        def counts(g):
            return np.array([r['tests'][scheduler][g]['factors'] for r in rows])
        total=counts('1')
        full=counts('full')
        for level in LEVELS:
            a=counts(level)
            delta=total-a
            maximum=total-full
            checks=[r['tests'][scheduler][level] for r in rows]
            results[level]=dict(mean=float(a.mean()),factors=interval(a.mean(),a[idx].mean(1)),
                capture=interval(100*delta.mean()/maximum.mean(),100*delta[idx].mean(1)/maximum[idx].mean(1)),
                first_only=int(sum(a==1)),ms=1000*np.mean([q['seconds'] for q in checks]),
                risk_width_pct=np.mean([100*(q['initial_hi']-q['initial_lo'])/r['truth'] for q,r in zip(checks,rows)]))
        tables[scheduler]=results
    pairs={}
    for scheduler in tables:
        def ms(g):return np.array([r['tests'][scheduler][g]['factors'] for r in rows])
        x,y=ms('16'),ms('shuffle16')
        pairs[scheduler]=interval(100*(1-x.mean()/y.mean()),100*(1-x[idx].mean(1)/y[idx].mean(1)))
    return dict(n=len(rows),schedulers=tables,spatial_vs_shuffle=pairs)


def closed(rows):
    idx=draw(rows)
    profiles={}
    for m in rows[0]['methods']:
        q=[r['methods'][m] for r in rows]
        profiles[m]=dict(n=len(q),ms=1000*np.mean([s['seconds'] for s in q]),
            capped=1000*np.mean([s['capped'] for s in q]),fine=np.mean([s['fine'] for s in q]),
            coarse=np.mean([s['coarse'] for s in q]),rhs=np.mean([s['direct_rhs'] for s in q]),
            tri=np.mean([s['preconditioner_rhs'] for s in q]),success=sum(s['accepted'] for s in q),
            hit300=sum(s['accepted'] and s['seconds']<=.3 for s in q),
            hit8=sum(s['accepted'] and s['fine']<=8 and s['coarse']<=512 for s in q))
    effects={}
    for key in ('seconds','capped','fine'):
        x=np.array([r['methods']['full'][key] for r in rows])
        effects[key]={}
        for other in profiles:
            if other=='full':
                continue
            y=np.array([r['methods'][other][key] for r in rows])
            effects[key][other]=dict(saving=interval(100*(1-x.mean()/y.mean()),100*(1-x[idx].mean(1)/y[idx].mean(1))),
                paired_median=float(np.median(y-x)),wins=int(sum(x<y)),ties=int(sum(x==y)))
    return dict(profiles=profiles,effects=effects)


def main(folder):
    def load(name):
        return json.loads((folder/(name+'.json')).read_text())
    r,d,b,t=load('fixed'),load('stopped'),load('boxes'),load('transfer')
    assert [v['seed'] for v in r]==list(range(95100,95228))
    assert [v['seed'] for v in d]==list(range(95400,95464))
    assert [v['seed'] for v in b]==list(range(93000,93128))
    for row in r:
        truth=np.mean(np.sort(row['values'])[-row['k']:])
        assert abs(truth-row['truth'])<1e-9 and abs(row['target']/truth-1-row['delta'])<1e-10
        for s,table in row['tests'].items():
            assert set(table)==set(LEVELS)
            for z in table.values():
                assert z['yes']==(truth<=row['target']) and z['factors']==1+len(z['ids'])
                assert z['last_lo']<=truth<=z['last_hi']
                assert (z['last_hi']<=row['target']) if z['yes'] else (z['last_lo']>row['target'])
                if s=='prefix':
                    assert z['ids']==row['order'][:len(z['ids'])]
    assert [v['seed'] for v in t]==list(range(95600,95632))
    for row in d+t:
        assert np.isclose(row['target'],1.08*min(v['truth'] for v in row['references'] if v['feasible']))
        valid=[int(st) for st,q in row['checkpoints'].items() if q['feasible'] and q['truth']<=row['target']]
        for q in row['methods'].values():
            assert q['accepted']==bool(valid) and q['step']==min(valid,default=48)
        for q in list(row['checkpoints'].values())+row['references']:
            assert np.isclose(np.mean(np.sort(q['values'])[-row['k']:]),q['truth'])
    by_tail={}
    for k in (1,6):
        subset=[x for x in b if x['k']==k and x['budget']]
        by_tail[str(k)]=dict(n=len(subset),full=sum(x['budget']==48 for x in subset),
            **{key:quantiles([x[key] for x in subset]) for key in ('actual','budget','pivotal')},
            equal=sum(x['budget']==x['pivotal'] for x in subset))
    for row in b:
        lo,hi=np.array(row['lo']),np.array(row['hi'])
        assert pivotal_count(lo,hi,row['k'],row['target'])==row['pivotal']<=row['budget']
    old=json.loads((HERE.parent/'refinement'/'test_designs.json').read_text())
    left=[v['checks']['field_plan']['fine']-v['checks']['field_width']['fine'] for v in old]
    diff=[1000*(v['checks']['single']['capped']-v['checks']['transport']['capped']) for v in old]
    fr=r+load('dev_fixed')
    dr=d+load('dev_stopped')
    idx=draw(t)
    tf=closed(t)
    counts=lambda m:np.array([r['methods'][m]['fine'] for r in t])
    span=counts('1')-counts('full')
    tf['capture']={}
    for m in ('half_x','half_y'):
        delta=counts('1')-counts(m)
        tf['capture'][m]=interval(100*delta.mean()/span.mean(),100*delta[idx].mean(1)/span[idx].mean(1))
    kernels=load('kernels')
    assert [v['seed'] for v in kernels]==list(range(94000,94032))
    ki=draw(kernels)
    ks=closed(kernels)
    ks['pair_speed']={}
    for name in ('half_x','half_y'):
        generic=np.array([v['methods'][name]['capped'] for v in kernels])
        special=np.array([v['methods'][name+'_pair']['capped'] for v in kernels])
        ks['pair_speed'][name]=interval(100*(1-special.mean()/generic.mean()),
                                        100*(1-special[ki].mean(1)/generic[ki].mean(1)))
        for v,orig in zip(kernels,old):
            for method in v['methods'].values():
                assert method['checked']==orig['checks']['transport']['checked']
                assert method['accepted']==orig['checks']['transport']['accepted']
            assert v['methods'][name]['fine']==v['methods'][name+'_pair']['fine']
    return dict(kernels=ks,fixed=fixed(r),by_k={str(k):fixed([v for v in r if v['k']==k]) for k in (1,6)},
        closed=closed(d),transfer=tf,archived_boxes=by_tail,archived_median_ms=float(np.median(diff)),
        archived_plan_ties=sum(v==0 for v in left),
        costs=dict(fixed_coarse=sum(v['proposer']+v['audit']+v['factors'] for v in fr),
            closed_coarse=sum(v['reference_coarse']+sum(z['coarse'] for z in v['methods'].values()) for v in dr),
            closed_fine=sum(v['audit_fine']+sum(z['fine'] for z in v['methods'].values()) for v in dr),
            closed_preconditioner_rhs=sum(v['methods']['pcg']['preconditioner_rhs'] for v in dr),
            old_box_coarse=sum(v['factors'] for v in b),
            transfer_coarse=sum(v['reference_coarse']+sum(z['coarse'] for z in v['methods'].values()) for v in t),
            kernel_coarse=sum(sum(z['coarse'] for z in v['methods'].values()) for v in kernels),
            kernel_fine=sum(sum(z['fine'] for z in v['methods'].values()) for v in kernels),
            transfer_fine=sum(v['audit_fine']+sum(z['fine'] for z in v['methods'].values()) for v in t),
            cpu={key:sum(v['cpu'] for v in vals) for key,vals in [('fixed',fr),('stopped',dr),('boxes',b),('transfer',t),('kernel',kernels)]},
            wall={key:sum(v['elapsed'] for v in vals) for key,vals in [('fixed',fr),('stopped',dr),('boxes',b),('transfer',t),('kernel',kernels)]}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=HERE)
    print(json.dumps(main(p.parse_args().input),indent=2,allow_nan=False))
