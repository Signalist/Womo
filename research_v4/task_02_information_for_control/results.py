"""Compare paired independent episodes and verify action, time, energy and observation traces."""
import gzip
import json
import numpy as np
import pandas as pd

rows=[];cases=[]
for stage,n in [('test',48),('outside',24)]:
    df=pd.read_csv(stage+'.csv')
    assert len(df)==n*2*10
    numeric=['J','success','energy','terminal_error','probes','probe_energy','probe_time','total_time',
             'correct','unique','alarm','plan_update_ms','bank_ms','plant_ms','theta_err','deadline_fallbacks',
             'solver_failures','first_J','post_probe_J','peak_decision_ms','mean_law_error']
    means=df.groupby(['group','method'])[numeric].mean()
    means.to_csv(stage+'_summary.csv')
    with gzip.open(stage+'_trace.jsonl.gz','rt') as f:
        traces=[json.loads(line) for line in f]
    assert len(traces)==len(df)
    paired={}
    for ep in traces:
        r=ep['result'];tr=ep['trace'];key=(ep['seed'],ep['group'])
        first=paired.setdefault(key,{})
        assert ep['method'] not in first
        first[ep['method']]=tr[0]['action']
        assert len(tr)==6 and np.isclose(sum(t['step_cost'] for t in tr),r['J'])
        assert np.isclose(sum(t['energy'] for t in tr),r['energy']) and r['energy']<=2.4+1e-9
        assert all(abs(t['action'])<=1+1e-10 and np.isclose(sum(t['after']),1) for t in tr)
    for d in paired.values():assert np.isclose(d['dual'],d['dual_blind_first'])
    for group,s in df.groupby('group'):
        s=s.copy()
        s['first_ptrue']=np.where(s.true_j==0,s.first_p0,1-s.first_p0)
        s['ptrue']=np.where(s.true_j==0,s.p0,1-s.p0)
        panels={m:r.set_index('seed').sort_index() for m,r in s.groupby('method')}
        ids=np.random.default_rng(4401).integers(n,size=(5000,n))
        for m,other in ([('dual',c) for c in panels if c!='dual']+
                        [('passive','prior_ce'),('passive','oracle'),('fixed','passive'),('info','passive')]):
            a,b=panels[m],panels[other]
            for metric in ['J','success','post_probe_J','first_J','energy','plan_update_ms','first_ptrue','ptrue']:
                d=(a[metric]-b[metric]).to_numpy()
                low,high=np.quantile(d[ids].mean(1),[.025,.975])
                rows.append(dict(stage=stage,group=group,method=m,other=other,metric=metric,mean_delta=d.mean(),
                                 lo=low,hi=high,n=n))
        # Operational case definitions, including zero-event groups. No selection for inference.
        a,b=panels['dual'],panels['passive']
        simple=panels['fixed']
        casesets={
          'passive_success_ambiguous':(b.success==1)&(b.unique==0),
          'fixed_more_first_information_but_costlier':(simple.first_ptrue>b.first_ptrue+.05)&(simple.J>b.J),
          'dual_more_first_information_lower_continuation_and_total':(a.first_ptrue>b.first_ptrue+.05)&(a.post_probe_J<b.post_probe_J)&(a.J<b.J),
          'using_first_observation_saves_over_10pct_continuation':a.post_probe_J<.9*panels['dual_blind_first'].post_probe_J,
          'outside_confident_and_costlier_than_feedback_minimax':(stage=='outside')&(a.unique==1)&(a.J>panels['robust_feedback'].J),
          'outside_confident_and_costlier_than_oracle':(stage=='outside')&(a.unique==1)&(a.J>panels['oracle'].J)
        }
        for case,flag in casesets.items():
            cases.append(dict(stage=stage,group=group,case=case,count=int(flag.sum()),n=n,seeds=' '.join(map(str,a.index[flag]))))
pd.DataFrame(rows).to_csv('paired.csv',index=False)
pd.DataFrame(cases).to_csv('cases.csv',index=False)
print('verified all probe/control histories, paired intervals and six case counts')

