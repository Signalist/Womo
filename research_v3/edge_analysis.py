import json
import numpy as np,pandas as pd
from common import *
def ci(v):
    v=np.asarray(v);g=np.random.default_rng(6711)
    s=v[g.integers(len(v),size=(5000,len(v)))].mean(1);return dict(delta=v.mean(),lo=np.quantile(s,.025),hi=np.quantile(s,.975))
first=Path.cwd()==p1
if first:
    results=[];summary=[];maxerr=0
    for name in ('proposal_check','correction'):
        d=pd.read_json(name+'.jsonl',lines=True)
        if name=='correction':
            d['ms']=d.steps.map(lambda s:np.mean([r['ms'] for r in s]));d['over']=d.steps.map(lambda s:np.mean([r['over'] for r in s]));d['exact']=d.steps.map(lambda s:sum(r['exact'] for r in s))
            d['fallback']=d.steps.map(lambda s:sum(r['fallback'] for r in s));d['discarded']=d.steps.map(lambda s:sum(r['late'] for r in s))
        for r in d.itertuples():
            u,t,_=goal(r.seed,'burgers',r.hold);a=np.array(r.actions);y=rollout(u,a[None],'burgers',r.hold,'numeric')
            maxerr=max(maxerr,abs(cost(y,a[None],t,r.hold)[0]-r.J))
        for (h,m),b in d.groupby(['hold','method']):
            summary.append(dict(study=name,hold=h,method=m,**b[[c for c in ['J','ms','over','exact','fallback','discarded','success','energy','terminal','failed'] if c in b]].mean().to_dict()))
        for h,b in d.groupby('hold'):
            # Average feature draws within each goal; companion table includes effects of each draw.
            y=b.groupby(['seed','method']).J.mean().unstack()
            for m in y:
                if m!='mpc':results.append(dict(study=name,hold=h,method=m,other='mpc',**ci(y[m]-y.mpc)))
            for other in ['exact_local','adaptive','gn']:
                if other in y:results.append(dict(study=name,hold=h,method='topk',other=other,**ci(y.topk-y[other])))
    assert maxerr<1e-10
    pd.DataFrame(results).to_csv('edge_paired.csv',index=False);pd.DataFrame(summary).to_csv('edge_summary.csv',index=False)
    print('All 496 edge episodes replayed; maximum cost difference',maxerr)
else:
    d=pd.read_csv('physical_check.csv');rows=[]
    for (f,q),b in d.groupby(['family','q']):
        for metric in ['correct','wrong','forced','cumulative_cost']:
            y=b.pivot(index='seed',columns='method',values=metric)
            for o in ['physical','leverage_hand','topt']:rows.append(dict(family=f,q=q,metric=metric,other=o,**ci(y.adaptive-y[o])))
    pd.DataFrame(rows).to_csv('physical_check_paired.csv',index=False)
    t=pd.read_csv('time_only_fixed.csv');assert t.unique.sum()==0 and len(t)==16*3*32
    print('All 1536 unchanged-waveform posteriors preserve both structures.')
