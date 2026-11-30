"""Produce publication-readable plots and derived tables directly from raw problem records."""
from pathlib import Path
import json
import platform
import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from elasticity import Mesh,Condition
from study import save_json

def read(path):
    return json.loads(Path(path).read_text())

def prepare():
    stats=read('results/test_summary.json')
    end=read('results/test_endpoints.json')
    rows=[read(p) for p in sorted(Path('runs/test').glob('*.json'))]
    sc=read('results/test_scores.json')
    ranks=read('results/rank_summary.json')
    final=pd.read_csv('results/refine.csv')
    fine_refs=pd.read_csv('results/fine_reference.csv').set_index('seed')
    for seed,idx in final.groupby('seed').groups.items():
        row=next(r for r in rows if r['seed']==seed)
        m=Mesh(16,Condition.draw(seed))
        fine=Mesh(32,m.c)
        with np.load(f'runs/test/{seed}.npz') as states:
            for i in idx:
                r=final.loc[i]
                rho=m.H@states[r.branch+'_'+r.state]
                rho64=rho.reshape(16,32).repeat(2,0).repeat(2,1).ravel()
                final.loc[i,'fine_feasible']=int(fine.connected(rho64) and rho64.mean()<=m.c.volume+1e-7)
        group=final.loc[idx]
        feasible=group[group.fine_feasible==1].J64.to_list()
        fr=fine_refs.loc[seed]
        if fr.active_feasible:
            feasible.append(fr.independent_J)
        best=min(feasible)
        final.loc[idx,'fine_best_known']=best
        final.loc[idx,'fine_qualified']=((group.fine_feasible==1)&(group.J64<=1.05*best)).astype(int)
    final.to_csv('results/refine_summary_rows.csv',index=False)
    methods=['r0','linear','coarse_score','scalar0','forward0','hermite0','response0','fine_free','fine_paid','downstream','hindsight','uniform','coarse']
    out=[]
    for n in methods:
        entries=[z[n] for z in end.values()]
        gaps={}
        for tag in [k for k in entries[0] if k.startswith('gap')]:
            vals=[a[tag] for a in entries if a[tag] is not None]
            gaps[tag+'_median']=np.median(vals) if vals else None
            gaps[tag+'_feasible_n']=len(vals)
        row=dict(method=n,**gaps)
        for key,v in stats[n].items():
            row[key]=v['mean']
            row[key+'_relative_or_pp']=v['effect']
            row[key+'_lo'],row[key+'_hi']=v['ci']
        out.append(row)
    pd.DataFrame(out).to_csv('results/outcomes.csv',index=False)
    # All 128 paired outcomes shown through confidence intervals on restricted time.
    names=['r0','fine_free','fine_paid','linear','coarse_score','scalar0','forward0','response0','hermite0','downstream','hindsight']
    labels=['Nearest retrieval','Exact initial compliance, free','Exact initial compliance, paid','Local sensitivity','Coarse forward FEM','Scalar surrogate','Forward displacement','Finite displacement change','Derivative-informed field','Predicted correction cost','Fastest continuation, hindsight']
    vals=np.array([100*stats[n]['time']['effect'] for n in names])
    cis=100*np.array([stats[n]['time']['ci'] for n in names]).T
    fig,ax=plt.subplots(figsize=(7.8,4.8),layout='constrained')
    for i,(x,lo,hi) in enumerate(zip(vals,*cis)):
        col='#9a5127' if names[i]=='hindsight' else '#216a72'
        ax.plot([lo,hi],[i,i],color=col,linewidth=2)
        ax.scatter(x,i,color=col,s=27,zorder=2)
    ax.axvline(0,color='#888888',linewidth=.8)
    ax.set_yticks(range(len(names)),labels)
    ax.invert_yaxis()
    ax.set_xlabel('Reduction in restricted mean time vs nearest retrieval (%)')
    ax.set_title('Time to independently verified quality on 128 paired problems',loc='left',fontsize=12)
    ax.grid(axis='x',alpha=.18)
    ax.spines[['right','top','left']].set_visible(False)
    fig.savefig('reports/time_to_quality.png',dpi=185)
    plt.close(fig)
    stream=pd.read_csv('results/streaming.csv')
    coverage={}
    for n,v in stream.groupby('method'):
        ok=v.verified.astype(bool)&(v.wall<=.1)
        coverage[n]=dict(success=int(ok.sum()),restricted_ms=1000*np.where(ok,v.wall,.1).mean(),
                         actual_fine=int((v.charged-1).sum()),independent=len(v),
                         wall_s=v.wall.sum(),p95_ms=1000*v.wall.quantile(.95))
    profiles={}
    for k in ['uniform','r0','coarse']:
        vals=[r['branch'][k] for r in rows]
        profiles[k]=dict(assembly_factor_backsolve_sensitivity_ms=(1000*np.mean([b['profile'] for b in vals],0)).tolist(),
            update_ms=1000*np.mean([b['oc_s'] for b in vals]),start_ms=1000*np.mean([b['setup'] for b in vals]),
            mesh_ms=1000*np.mean([r['mesh_s'] for r in rows]),independent_ms=1000*np.mean([b['verify']+r['ref_setup'] for r,b in zip(rows,vals)]),
            other_in_trajectory_ms=1000*np.mean([b['all_s']-b['setup']-r['mesh_s']-b['oc_s']-sum(b['profile']) for r,b in zip(rows,vals)]))
    fine_summary={}
    for kind,g in final.groupby('state'):
        fine_summary[kind]=dict(n=len(g),median_refine_rel=float((g.J64/g.J32-1).median()),original_count=int(g.fine_meets_original_target.sum()),
            normalized_count=int(g.fine_qualified.sum()),fine_feasible=int(g.fine_feasible.sum()))
    g=final[final.state=='final']
    fine_summary['binary']=dict(connected=int(g.binary_connected.sum()),n=len(g),median_gray=g.grayness.median(),
                                median_J_ratio=(g.binary_J32/g.J32).median(),p95_J_ratio=(g.binary_J32/g.J32).quantile(.95))
    for n in ['r0','fine_free','response0','linear','downstream']:
        subset=g[g.apply(lambda r:r.branch==('r0' if n=='r0' else 'r'+str(sc[str(r.seed)][n]['index'])),axis=1)]
        fine_summary[n]=dict(qualified=int(subset.fine_qualified.sum()),n=len(subset))
    cold=read('results/cold.json')['cold']
    cold_summary={n:{k:float(np.median([d[k] for d in cold if d['method']==n])) for k in ['bank_s','model_s','online_s','total_s']} for n in ['r0','response0']}
    save_json('results/audit_summary.json',dict(stream=coverage,profiles=profiles,fine=fine_summary,cold=cold_summary))

if __name__=='__main__':
    prepare()
