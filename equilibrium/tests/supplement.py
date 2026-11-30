from pathlib import Path
import json
import numpy as np
base=Path('equilibrium/results')
def read(n):
    return json.loads((base/(n+'.json')).read_text())
def save(n,x):
    (base/(n+'.json')).write_text(json.dumps(x,indent=1))
def avg(r,k):
    return float(np.mean([v[k] for v in r]))
def paired(rows,group,method,ref,k,stratum):
    ids=sorted({r[group] for r in rows})
    totals={m:np.array([sum(v[k] for v in rows if v[group]==i and v['method']==m) for i in ids]) for m in [method,ref]}
    rng=np.random.default_rng(80013)
    st=np.array([stratum(i) for i in ids])
    idx=np.concatenate([rng.choice(a,(5000,len(a))) for s in np.unique(st) if len(a:=np.flatnonzero(st==s))],axis=1)
    a,b=totals[method],totals[ref]
    return [float(1-a.mean()/b.mean()),*np.percentile(1-a[idx].mean(axis=1)/b[idx].mean(axis=1),[2.5,97.5]).tolist()]
pan=read('panel')+read('panel_anchor')
out={'panel':{},'replay':{},'scale':{},'limits':{},'cost':{},'caseflow':{}}
for m in sorted({v['method'] for v in pan}):
    a=[v for v in pan if v['method']==m]
    out['panel'][m]={k:avg(a,k) for k in ['seconds','solves','rhs']}
    out['panel'][m]['zero']=sum(v['seen']==0 for v in a)
    if 'point_opt' in a[0]:
        out['panel'][m]['beats_hindsight_static']=sum(v['seen']<v['point_opt'] for v in a)
for m in ['scalar','single_anchor','static','operator_upper']:
    out['panel']['operator_vs_'+m]={k:paired(pan,'seed','operator',m,k,lambda i:i%4) for k in ['seconds','solves','rhs']}
rep=read('replay')
for r in rep:r['method']=r['kind']
for m in ['single','pcg','direct','transport']:
    a=[r for r in rep if r['kind']==m]
    out['replay'][m]={k:avg(a,k) for k in ['fine','coarse','seconds','marginal','tri_rhs','reference_audit']}
    out['replay'][m]['success']=sum(x['success'] for x in a)
    if m!='transport':
        out['replay']['transport_vs_'+m]=paired(rep,'seed','transport',m,'marginal',lambda i:i%8)
r=read('scale')
for ny,N in [(24,48),(24,192),(24,768),(48,192)]:
    for m in ['direct','single','transport']:
        a=[x for x in r if x['ny']==ny and x['N']==N and x['method']==m]
        assert len(a)==16
        out['scale'][f'{ny}_{N}_{m}']={k:avg(a,k) for k in ['seconds','solves','audit']}
f=read('failure')
for amp in [.25,.85,2.]:
    out['limits'][str(amp)]=[avg([v for v in f if v['amp']==amp and v['k']==k],'solves') for k in [1,6,48]]
b=read('binary')
out['limits']['binary']=dict(n=len(b),path=sum(v['connect'][0] for v in b),strict=sum(v['connect'][1] for v in b),
                             qualified=sum(v['connect'][0] and v['volume']<=.430001 and v['ratio']<=1 for v in b))
t=read('taylor')
out['limits']['taylor']=[max(v['errors'][-1] for v in t),max(v['force_balance'] for v in t)]
ref=read('refine')
out['limits']['external_sparse_max']=max(v['max_relative'] for v in ref if v['ny']==24)
a=[v for v in ref if v['ny']==36]
b={(v['i'],v['kind']):v for v in ref if v['ny']==24}
out['limits']['resolution']=dict(n=len(a),flip=sum((v['risk']<=v['target'])!=(b[v['i'],v['kind']]['risk']<=v['target']) for v in a),
                                median_risk_change=float(np.median([v['risk']/b[v['i'],v['kind']]['risk']-1 for v in a])))
d=read('analysis')
setup=sum(v['seconds'] for v in read('mesh_constants').values())
saving=d['deploy']['galerkin_direct']['raw_time'][0]-d['deploy']['galerkin_transport']['raw_time'][0]
out['cost']=dict(compile_both_meshes=setup,raw_saving=saving,break_even_tasks=int(np.floor(setup/saving))+1,
                reference_cpu=d['cost']['test_cpu'],peak_mib=d['cost']['rss_kib']/1024,
                study_coarse=d['cost']['refs_coarse']+d['cost']['benchmark_generator_coarse']+d['cost']['exact_coarse'],
                study_fine=d['cost']['refs_fine']+d['cost']['refine_audits']+d['cost']['benchmark_judge_fine'])
for gen in ['galerkin','working','learn']:
    nopen=npath=nperf=strict=0
    for s in range(82000,82128):
        t=read('holdout/'+str(s));q=t['generators'][gen]
        if not any(a['checks']['transport']['accept'] for a in q):
            nopen+=1
            if not any(a['truth']<=t['target'] for a in q):nperf+=1
            else:npath+=1
        strict+=int(q[-1]['connected'][1])
    out['caseflow'][gen]=dict(fail=nopen,performance=nperf,geometry_at_good_points=npath,strict_endpoint=strict)
initial=read('initial_control')
cold=read('cold_cli')
out['initial']={}
for m in ['direct','single','transport']:
    a=[v for v in initial if v['method']==m]
    out['initial'][m]=dict(hits=sum(v['accepted'] and v['seconds']<=.3 for v in a),uniform=sum(v['step']==1 for v in a),
                           mean_capped=avg(a,'capped'),fine=avg(a,'fine'))
out['initial']['gain']=paired(initial,'seed','transport','direct','capped',lambda i:i%8)
out['cold_cli']={m:avg([v for v in cold if v['mode']==m],'process_wall') for m in ['cold','prepared','direct']}
save('supplement',out)
print(json.dumps(out,indent=1))
