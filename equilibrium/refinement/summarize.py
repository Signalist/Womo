"""Recompute every new comparison from paired, independent problem records."""
import json
import ast
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from qualify import risk

HERE=Path(__file__).resolve().parent


def read(name,first,n):
    rows=json.loads((HERE/(name+'.json')).read_text())
    assert [r['seed'] for r in rows]==list(range(first,first+n))
    return rows


def paired(rows,method,base,key):
    rng=np.random.default_rng(94177)
    a=np.array([r['checks'][method][key] for r in rows])
    b=np.array([r['checks'][base][key] for r in rows])
    groups=[(r['family'],r['k']) for r in rows]
    samples=[]
    for g in sorted(set(groups)):
        idx=np.array([i for i,h in enumerate(groups) if g==h])
        samples.append(rng.choice(idx,size=(5000,len(idx))))
    ids=np.concatenate(samples,axis=1)
    ci=np.quantile(100*(1-a[ids].mean(1)/b[ids].mean(1)),[.025,.975])
    return dict(n=len(a),method=method,baseline=base,metric=key,mean=float(a.mean()),
                base_mean=float(b.mean()),saving=100*(1-a.mean()/b.mean()),ci=ci.tolist(),
                wins=int(sum(a<b)),losses=int(sum(a>b)),ties=int(sum(a==b)))


def distribution(values,n):
    a=np.asarray(values)
    return dict(mean=float(a.mean()),median=float(np.median(a)),p90=float(np.quantile(a,.9)),
                maximum=int(a.max()),zero=int(sum(a==0)),full=int(sum(a==n)),n=len(a))


def budgets(pairs,n):
    out={}
    for subset,seq in [('all',pairs),('undecided',[t for t in pairs if t[0]>0])]:
        a=np.asarray(seq)
        out[subset]={k:distribution(v,n) for k,v in zip(('eligible','switch','actual'),
                                                          [a[:,0],np.minimum(a[:,0],a[:,1]),a[:,2]])}
    return out


def fixed(rows):
    for r in rows:
        assert np.isclose(risk(r['values'],r['k']),r['truth']) and all(
            m['yes']==(r['truth']<=r['target']) for m in r['checks'].values())
        m=r['checks']['field_plan']
        outside=abs(r['truth']-r['target'])>.009*r['target']+m['solved_guard']
        assert not outside or (not m['fallback'] and m['extra']<=min(m['unconditional'],m['width_plan']))
        for method in r['checks'].values():
            assert np.all(np.diff(method['candidate_path'])<=0)
    conic=[r for r in rows if 'scalar_cone' in r['checks']]
    checks=[r['checks'] for r in rows]
    W='field_width'
    P='field_plan'
    pairs=[(r[W]['unconditional'],r[P]['width_plan'],r[W]['extra']) for r in checks]
    strata={}
    for k,delta in sorted(set((r['k'],r['delta']) for r in rows)):
        subset=[r['checks'] for r in rows if (r['k'],r['delta'])==(k,delta)]
        strata[f'{k},{delta}']={m:round(np.mean([v[m]['factors'] for v in subset if m in v]),3)
                               for m in (W,P,'scalar_ratio','scalar_cone')}
    return dict(comparisons=[paired(rows,W,'scalar_ratio','factors'),paired(conic,W,'scalar_cone','factors'),
                             paired(rows,P,W,'factors'),paired(conic,'scalar_cone','scalar_ratio','factors')],
                budgets=budgets(pairs,48),strata=strata,
                mean_ms={m:1000*np.mean([v[m]['seconds'] for v in checks if m in v]) for m in checks[0]},
                lp=sum(v['scalar_cone']['lp'] for v in [r['checks'] for r in conic]),
                replay_unresolved=sum(r[W]['scalar_replay'] is None for r in checks),
                replay_plan_unresolved=sum(r[P]['scalar_replay'] is None for r in checks),
                plan_chosen=sum(r[P]['use_plan'] for r in checks),fallback=sum(r[P]['fallback'] for r in checks),
                max_violation=max(v['violation'] for row in checks for v in row.values()))


def design(rows):
    methods=list(rows[0]['checks'])
    for r in rows:
        assert np.isclose(r['target'],1.08*min(s['truth'] for s in r['references'] if s['feasible']))
        assert all(np.isclose(s['truth'],risk(s['values'],r['k'])) for s in r['checkpoints'].values())
        good=[int(k) for k,p in r['checkpoints'].items() if p['feasible'] and p['truth']<=r['target']]
        assert all(s['accepted']==bool(good) and s['step']==min(good,default=48) for s in r['checks'].values())
    effects=[paired(rows,m,b,t) for m,b in [('transport','direct'),('transport','single'),
                ('field_width','single'),('field_plan','single'),('field_plan','field_width'),
                ('field_width','transport'),('field_plan','transport')] for t in ('capped','seconds','fine')]
    def profile(rs,m):
        q=[r['checks'][m] for r in rs]
        return dict(n=len(q),success=sum(s['accepted'] for s in q),
            hits300=sum(s['accepted'] and s['seconds']<=.3 for s in q),
            hits96=sum(s['accepted'] and s['fine']<=96 and s['coarse']<=512 for s in q),
            hits8=sum(s['accepted'] and s['fine']<=8 and s['coarse']<=512 for s in q),
            capped_ms=1000*np.mean([s['capped'] for s in q]),ms=1000*np.mean([s['seconds'] for s in q]),
            fine=np.mean([s['fine'] for s in q]),coarse=np.mean([s['coarse'] for s in q]),
            rhs=np.mean([s['fine_rhs'] for s in q]))
    return dict(comparisons=effects,profiles={m:profile(rows,m) for m in methods},
                strata={fam:{m:profile([r for r in rows if r['family']==fam],m) for m in methods}
                        for fam in sorted(set(r['family'] for r in rows))},
                paths_checked={m:sum(len(r['checks'][m]['checked']) for r in rows) for m in methods})


if __name__=='__main__':
    dev=read('dev_states',92000,8)
    test=read('test_states',93000,128)
    edge=read('boundary_states',93200,16)
    design_rows=read('test_designs',94000,64)
    panel=read('panel_budgets',86000,32)
    parts=[(g['budget'],g['plan'],len(g['seen'])) for r in panel for g in r['goals']]
    fixed_rows=dev+test+edge
    resources=dict(fixed_mesh_24x12=sum(r['coarse_proposer']+r['audit_factors']+
                 sum(m['factors'] for m in r['checks'].values()) for r in fixed_rows),
        fixed_lp=sum(sum(m['lp'] for m in r['checks'].values()) for r in fixed_rows),
        closed_coarse=sum(r['audit_coarse']+sum(m['coarse'] for m in r['checks'].values()) for r in design_rows),
        closed_fine=sum(r['audit_fine']+sum(m['fine'] for m in r['checks'].values()) for r in design_rows),
        port_coarse=sum(r['coarse']+r['audit_factors'] for r in panel),
        cpu_seconds={s:sum(r['cpu'] for r in rr) for s,rr in [('fixed',fixed_rows),('stopped',design_rows),('panel',panel)]},
        elapsed_seconds={s:sum(r['elapsed'] for r in rr) for s,rr in [('fixed',fixed_rows),('stopped',design_rows),('panel',panel)]})
    out=dict(test=fixed(test),boundary=fixed(edge),design=design(design_rows),panel=budgets(parts,96),resources=resources)
    upper=read('upper_audit',94000,64)
    calls=[q for r in upper for q in r['trace']]
    unresolved=[q for q in calls if q['bound']]
    out['upper_replay']=dict(checks=len(calls),prep=sum(q['prep'] for q in calls),
        extra=sum(q['extra'] for q in calls),unresolved=len(unresolved),
        bound=distribution([q['bound'] for q in unresolved],48),
        actual=distribution([q['extra'] for q in unresolved],48))
    resources['upper_replay']=dict(coarse=sum(r['coarse'] for r in upper),fine=sum(r['fine'] for r in upper),
                                  cpu_seconds=sum(r['cpu'] for r in upper))
    pilot_queries=sum(q for line in (HERE/'pilot.log').read_text().splitlines()
                      for _,q in ast.literal_eval(line.split(' ',2)[2]))
    resources['pilot_coarse']=sum(r['coarse_proposer']+r['audit_factors']+1 for r in dev)+pilot_queries
    resources['mode_check_coarse']=int((HERE/'modes.log').read_text().split()[-2])
    signrows=out['test']['comparisons'][:2]+[e for e in out['design']['comparisons']
                    if e['method']=='transport' and e['metric']=='capped']
    sign=[]
    for r in signrows:
        p=binomtest(r['wins'],r['wins']+r['losses'],.5).pvalue
        sign.append(dict(method=r['method'],baseline=r['baseline'],metric=r['metric'],
                         wins=r['wins'],losses=r['losses'],ties=r['ties'],p=float(p)))
    last=0.
    for i,j in enumerate(sorted(range(len(sign)),key=lambda j:sign[j]['p'])):
        last=max(last,min(1.,(len(sign)-i)*sign[j]['p']))
        sign[j]['holm']=last
    out['post_hoc_sign']=sign
    print(json.dumps(out,indent=2,allow_nan=False))
