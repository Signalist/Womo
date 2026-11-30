import json
from pathlib import Path
import numpy as np
from holdout import ROOT,POINTS

families=['iid','iid-worst','load','load-worst','clamp','clamp-worst','localized','localized-worst']
data=[json.loads((ROOT/f'{s}.json').read_text()) for s in range(82000,82128)]
strata=np.array([r['family'] for r in data])
rng=np.random.default_rng(80013)
boot=np.concatenate([rng.choice(ix,size=(5000,len(ix)),replace=True) for f in families
                     if len(ix:=np.where(strata==f)[0])],axis=1)
def stat(a):
    a=np.array(a,float)
    return [float(np.mean(a)),*np.percentile(a[boot].mean(axis=1),[2.5,97.5]).tolist()]
def gain(a,b):
    a,b=np.array(a),np.array(b)
    bs=1-a[boot].mean(axis=1)/b[boot].mean(axis=1)
    return [float(1-a.mean()/b.mean()),*np.percentile(bs,[2.5,97.5]).tolist()]
def stages(row,gen,method,coerc=False):
    sec=row['setup']+(row['coercivity'] if coerc and method!='direct' else 0.)
    fine=0
    values=[]
    for a in row['generators'][gen]:
        d=a['checks'][method]
        fine+=d['solves']
        sec+=d['seconds']
        values.append((sec+a['online'],fine,a['coarse'],d['accept'],a['truth']/row['target']*1.08,
                       a['connected'][0],a['audit_seconds']))
    return values
def outcome(row,gen,method,cap=.3,calls=10**9,coarse=10**9,cold=False,audit=False):
    sequence=stages(row,gen,method,cold)
    best=None
    for t,n,c,yes,j,feasible,dt in sequence:
        if t+(dt if audit else 0)>cap or n>calls or c>coarse:
            break
        if feasible:
            best=j if best is None else min(best,j)
        if yes:
            return t+(dt if audit else 0),True,n,c,best
    return cap,False,sequence[-1][1],sequence[-1][2],best
out={'deploy':{},'family':{},'exact':{},'curves':[],'cost':{},'reference':{}}
methods=['direct','transport','single','ratio','cold']
for g in ['galerkin','working','learn']:
    outcomes={}
    for m in methods:
        a=[outcome(r,g,m) for r in data]
        z=[outcome(r,g,m,cap=1e8,calls=96,coarse=512) for r in data]
        full=[outcome(r,g,m,cap=1e8) for r in data]
        stages_all=[stages(r,g,m) for r in data]
        # Stop on the actual first eligible success. Full 48-step cost on failure.
        uncapped=[next((v for v in seq if v[3]),seq[-1]) for seq in stages_all]
        audit=[outcome(r,g,m,audit=True) for r in data]
        cold=[outcome(r,g,m,cold=True) for r in data]
        check_costs=[]
        for row,ss in zip(data,stages_all):
            t=0.
            for v,el in zip(ss,row['generators'][g]):
                t+=el['checks'][m]['seconds']
                if v[3]:
                    break
            check_costs.append(t)
        d=dict(time=stat([x[0] for x in a]),success_time=sum(x[1] for x in a),success_solve=sum(x[1] for x in z),
               success_any=sum(x[1] for x in full),cold_time=stat([x[0] for x in cold]),
               added_audit_time=stat([x[0] for x in audit]),fine=stat([x[1] for x in uncapped]),
               coarse=stat([x[2] for x in uncapped]),raw_time=stat([x[0] for x in uncapped]),
               check_time=stat(check_costs))
        outcomes[m]=(a,check_costs)
        out['deploy'][g+'_'+m]=d
        for budget in [.04,.08,.12,.18,.24,.30,.50]:
            eligible=[[(t,n,c,yes,j) for t,n,c,yes,j,ok,dt in ss if t<=budget and ok] for ss in stages_all]
            best=[min(x[4] for x in e) for e in eligible if e]
            out['curves'].append(dict(gen=g,method=m,unit='seconds',budget=budget,success=sum(any(x[3] for x in e) for e in eligible),
                                      verified_oracle_median_ratio=float(np.median(best)) if best else None,n_with_design=len(best)))
        for budget in [2,4,8,16,32,48,96,192]:
            eligible=[[(t,n,c,yes,j) for t,n,c,yes,j,ok,dt in ss if n<=budget and c<=512 and ok] for ss in stages_all]
            best=[min(x[4] for x in e) for e in eligible if e]
            out['curves'].append(dict(gen=g,method=m,unit='fine_factors',budget=budget,success=sum(any(x[3] for x in e) for e in eligible),
                                      verified_oracle_median_ratio=float(np.median(best)) if best else None,n_with_design=len(best)))
    for m in ['direct','single','ratio','cold']:
        a,ta=outcomes['transport']
        b,tb=outcomes[m]
        out['deploy'][g+'_transport_vs_'+m]=dict(capped_gain=gain([v[0] for v in a],[v[0] for v in b]),
            verifier_gain=gain(ta,tb),success_diff=stat([int(x[1])-int(y[1]) for x,y in zip(a,b)]))
    for f in families:
        rows=[r for r in data if r['family']==f]
        out['family'][g+'_'+f]={m:dict(success=sum(outcome(r,g,m)[1] for r in rows),
                                       avg=np.mean([outcome(r,g,m)[0] for r in rows])) for m in methods}
exact={}
for m in ['full','transport','history','static']:
    last=[r['exact'][m]['trace'][-1] for r in data]
    exact[m]=([x['seconds'] for x in last],[x['solves'] for x in last])
    mismatches=sum(set(t['ids'])!=set(b['ids']) for r in data for t,b in zip(r['exact'][m]['trace'],r['exact']['full']['trace']))
    assert mismatches==0
    out['exact'][m]=dict(seconds=stat(exact[m][0]),solves=stat(exact[m][1]),mismatches=mismatches,
        ambiguous=sum(t['ambiguous'] for r in data for t in r['exact'][m]['trace']),
        max_design_error=max(r['exact'][m]['err'] for r in data))
for m in ['full','history','static']:
    out['exact']['transport_vs_'+m]=dict(time=gain(exact['transport'][0],exact[m][0]),solves=gain(exact['transport'][1],exact[m][1]),
             median_paired_solve_gain=float(np.median(1-np.array(exact['transport'][1])/exact[m][1])))
out['reference']=dict(uniform_best=sum(min((x for x in r['refs'] if x['feasible']),key=lambda a:a['j'])['step']==1 for r in data),
    only_uniform=sum(not any(x['feasible'] and x['step']!=1 for x in r['refs']) for r in data))
out['cost']=dict(tickets=len(data),test_cpu=sum(r['cpu'] for r in data),test_wall=sum(r['seconds'] for r in data),
    refs_coarse=sum(r['refcost']['coarse'] for r in data),refs_fine=sum(r['refcost']['fine'] for r in data),
    reference_seconds=sum(r['refcost']['seconds'] for r in data),refine_audits=128*18*48,
    benchmark_generator_coarse=sum(r['generators'][g][-1]['coarse'] for r in data for g in ['galerkin','working','learn']),
    benchmark_judge_fine=sum(c['solves'] for r in data for stream in r['generators'].values() for q in stream for c in q['checks'].values()),
    exact_coarse=sum(e['trace'][-1]['solves'] for r in data for e in r['exact'].values()),rss_kib=max(r['maxrss_kib'] for r in data),
    coercivity=stat([r['coercivity'] for r in data]),mesh_setup=stat([r['setup'] for r in data]),
    checked=sum(1 for r in data for stream in r['generators'].values() for q in stream for c in q['checks'].values() if c['lower'] is not None),
    audit_candidates=128*18,external_error=max(c['error'] for r in data for stream in r['generators'].values() for q in stream for c in q['checks'].values()))
Path('equilibrium/results/analysis.json').write_text(json.dumps(out,indent=1))
print('complete',out['deploy']['galerkin_transport_vs_direct'],out['deploy']['galerkin_transport_vs_single'],out['exact']['transport_vs_static'])
