"""Paired estimates resample design problems within their design strata."""
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/f'{name}.json').read_text())


def resamples(strata):
    groups=defaultdict(list)
    for i,s in enumerate(strata):
        groups[s].append(i)
    rng=np.random.default_rng(104905)
    return np.concatenate([rng.choice(g,(5000,len(g))) for g in groups.values()],axis=1)


def reduction(a,b,sel):
    """Mean paired reduction, positive favors the first method."""
    a,b=np.asarray(a),np.asarray(b)
    dif=b-a
    return [float(dif.mean()),*np.quantile(dif[sel].mean(axis=1),[.025,.975]).tolist()]


def elastic_report(E):
    out={}
    for group,name,rows in [('near_smooth','near',[r for r in E if not r['defect']]),
                            ('near_defects','near',[r for r in E if r['defect']]),
                            ('declared','declared',[r for r in E if r['defect']])]:
        samples=resamples([(r['family'],r['delta']) for r in rows])
        cond=[r['targets'][name]['checks'] for r in rows]
        modes={}
        for m in sorted(cond[0]):
            ns=[len(r[m]['ids']) for r in cond]
            ts=[r[m]['seconds']*1000 for r in cond]
            modes[m]=dict(fine=np.mean(ns),ms=np.mean(ts),nominal_only=ns.count(1))
        def compare(a,b):
            return dict(factors=reduction([len(r[a]['ids']) for r in cond],[len(r[b]['ids']) for r in cond],samples),
                        ms=reduction([1000*r[a]['seconds'] for r in cond],[1000*r[b]['seconds'] for r in cond],samples),
                        fewer=sum(len(r[a]['ids'])<len(r[b]['ids']) for r in cond))
        out[group]=dict(n=len(rows),methods=modes,pairs={str(g):compare('joint'+str(g),'box'+str(g)) for g in (1,4)})
    return out


def designs_report(S):
    out={}
    for group,rows in [('all',S),('smooth',[r for r in S if not r['defect']]),('defects',[r for r in S if r['defect']])]:
        samples=resamples([(r['family'],r['defect'],r['factor']) for r in rows])
        runs=[r['methods'] for r in rows]
        modes={}
        for method in sorted(runs[0]):
            v=[r[method] for r in runs]
            modes[method]={k:float(np.mean([s[k] for s in v])) for k in ('fine','tri_rhs','coarse','seconds','capped')}
            modes[method].update(success=sum(s['accept'] for s in v),deadline=sum(s['within'] for s in v))
        pairs={}
        for m in ('box','simple','full','pcg','direct'):
            pairs[m]={k:reduction([v['joint'][k]*scale for v in runs],[v[m][k]*scale for v in runs],samples)
                      for k,scale in [('fine',1),('capped',1000),('seconds',1000)]}
            pairs[m]['fewer']=sum(v['joint']['fine']<v[m]['fine'] for v in runs)
        out[group]=dict(methods=modes,pairs=pairs)
    return out


def darcy_report(D):
    t=[t for row in D for t in row['thresholds']]
    modes={}
    for m in sorted(t[0]['policies']):
        p=[r['policies'][m] for r in t]
        modes[m]=dict(depth=dict(Counter(r['depth'] for r in p)),nominal=sum(r['nominal'] for r in p),
                      member=sum(r['member'] for r in p),seconds=sum(r['seconds'] for r in p),planning=sum(r['planning'] for r in p))
    return dict(specimens=len(D),thresholds=len(t),instances=8*len(t),modes=modes,
                depth_two_specimens=sum(x['witness'] is not None for x in D),max_audit_error=max(x['max_audit_error'] for x in D),
                calibration_factors=sum(x['calibrated'] for x in D),audit=sum(x['audits'] for x in D),
                calibration_seconds=sum(x['calibration_seconds'] for x in D))


def water_report(data):
    rows=data['choices']
    previous={1781,8062,9843}
    out={}
    for label,items in [('all',rows),('new_re',[x for x in rows if x['re'] not in previous])]:
        out[label]=dict(n=len(items),early_best=sum(x['early']==x['late'] for x in items),
                        transferred_best=sum(x['transferred']==x['late'] for x in items),
                        lowest_best=sum(min(x['frequencies'])==x['late'] for x in items),
                        wins_over_lowest=sum(x['vs_lowest']>1e-12 for x in items),
                        ties_with_lowest=sum(abs(x['vs_lowest'])<=1e-12 for x in items),
                        losses_to_lowest=sum(x['vs_lowest'] < -1e-12 for x in items))
        for key in ('regret','transferred_regret','lowest_regret'):
            out[label][key]={word:float(fn([x[key] for x in items])) for word,fn in [('median',np.median),('max',np.max),('mean',np.mean)]}
    return out


def main():
    E,S,D,A=load('elastic'),load('stopped'),load('darcy'),load('ambiguity')
    assert [x['seed'] for x in E]==list(range(104000,104128)) and [x['seed'] for x in S]==list(range(106000,106064))
    costs={'elastic':{k:sum(r[k] for r in E) for k in ('proposer','audits','online','wall','cpu')},
           'stopped':{k:sum(r[k] for r in S) for k in ('audit_coarse','audit_fine','wall','cpu')},
           'darcy':{k:sum(r[k] for r in D) for k in ('calibrated','audits','wall','cpu')},
           'ambiguity':{k:A[k] for k in ('cpu','wall')}}
    costs['stopped'].update({k:sum(s[k] for r in S for s in r['methods'].values()) for k in ('fine','coarse','tri_rhs')})
    costs['ambiguity'].update({k:sum(r[k] for r in A['rows']) for k in ('proposer','nominal')})
    costs['darcy']['online']=sum(p['member']+p['nominal'] for r in D for t in r['thresholds'] for p in t['policies'].values())
    amb={name:{m:dict(Counter(x['tests'][name][m]['label'] for x in A['rows'] if name in x['tests']))
                        for m in ('four','split','full')} for name in ('near','declared')}
    P,R=load('pairs'),load('pair_replay')
    for name,obj in [('pairs',P),('pair_replay',R)]:
        costs[name]={k:obj[k] for k in ('wall','cpu')}
        costs[name]['proposer']=sum(x.get('proposer',0) for x in obj['rows'])
        costs[name]['factors']=sum(x.get('nominal',x.get('paid',0)) for x in obj['rows'])
    pivotal=dict(initially_decisive=sum(x['full']!='opposite' for x in P['rows']),
                 affected=sum(bool(x['pivotal']) for x in P['rows']),merges=sum(len(x['pivotal']) for x in P['rows']),
                 additional=dict(Counter(len(m['ids'])-1 for x in R['rows'] for m in x['merges'] if m['pivotal'])))
    water=load('piv')
    costs['piv']={k:water[k] for k in ('bytes','cpu','wall')}
    print(json.dumps(dict(piv=water_report(water),pair_merge=pivotal,elastic=elastic_report(E),stopped=designs_report(S),darcy=darcy_report(D),ambiguity=amb,
                          cost=costs),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
