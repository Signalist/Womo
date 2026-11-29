"""Matched target/feature comparison; the same resampled feature index is used across paired targets."""
import json,sys
from pathlib import Path
import pandas as pd,numpy as np
folder=Path.cwd();first=folder.name.startswith('path_01')
cfg=json.loads(Path('config.json').read_text());features=cfg.get('features',cfg.get('feature_seeds'))
def dump(df,name):df.to_csv(name,index=False,float_format='%.10g')
def paired(d,group,candidate,opponents,metrics,name):
    rows=[];seeds=[]
    for idx,b in d.groupby(group):
        spec=dict(zip(group,idx if isinstance(idx,tuple) else [idx]))
        for other in opponents:
            if other==candidate:continue
            for metric in metrics:
                x=b[b.method==candidate].pivot(index='seed',columns='fs',values=metric).sort_index()
                y=b[b.method==other].pivot(index='seed',columns='fs',values=metric).reindex(x.index)
                yy=y.to_numpy() if len(y.columns)>1 else np.broadcast_to(y.to_numpy(),x.shape)
                xx=x.to_numpy(dtype=float);diff=xx-yy.astype(float)
                if not np.isfinite(diff).all():continue
                rng=np.random.default_rng(91129);si=rng.integers(0,len(x),(2500,len(x)));fi=rng.integers(0,len(x.columns),(2500,len(x.columns)))
                vals=diff[si[:,:,None],fi[:,None,:]].mean(axis=(1,2));lo,hi=np.quantile(vals,[.025,.975])
                rows.append(dict(**spec,candidate=candidate,other=other,metric=metric,delta=diff.mean(),lo=lo,hi=hi,relative=diff.mean()/max(abs(yy.mean()),1e-12),goals=len(x),features=len(x.columns)))
                for fs,v in zip(x.columns,diff.mean(0)):seeds.append(dict(**spec,other=other,metric=metric,fs=fs,delta=v))
    dump(pd.DataFrame(rows),name+'_paired.csv');dump(pd.DataFrame(seeds),name+'_feature.csv')
records=[]
for mode in ('work','wall'):
    for f in sorted(folder.glob(mode+'_*.jsonl')):
        with f.open() as lines:
            for l in lines:
                r=json.loads(l);stats=r.pop('steps');assert len(stats)==6
                s=pd.DataFrame(stats);r['ms']=s.ms.mean();r['p95_step_ms']=s.ms.quantile(.95);r['over']=s.over.mean();r['fallback']=s.fallback.mean()
                r['exact_calls']=s.exact.sum();r['transitions']=s.transitions.sum();r['late']=s.get('late',s.get('dropped')).sum()
                r['cheap_calls']=s.cheap.sum() if first else s.evaluated.sum()-s.exact.sum();r['linear_calls']=s.linear.sum() if first else 0
                records.append(r)
d=pd.DataFrame(records);group=['mode','hold','tier'] if first else ['mode','family','hold','term']
expected=cfg['test_count']*2*2*2*(18 if first else 2*15)
assert len(d)==expected,(len(d),expected)
assert not d.duplicated(group+['seed','fs','method']).any() and np.isfinite(d.J).all()
mets=['J','success','failed','energy','terminal','ms','p95_step_ms','over','fallback','late','exact_calls','cheap_calls','linear_calls','transitions','plant_s']
dump(d.groupby(group+['method'])[mets].mean().reset_index(),'summary.csv');paired(d,group,'adaptive' if first else 'task',cfg['methods'],['J','success','ms','energy'],'control')
p=pd.read_csv('testpool.csv' if first else 'offline.csv');gr=['hold','tier'] if first else ['family','hold','term']
metrics=['regret','elite_regret','miss','recall'] if first else ['field','response','interaction','sensitivity_rel','rank','regret','elite_regret','gap','flip','elite_mae','elite_miss','top_miss','inter_rms']
dump(p.groupby(gr+['method'])[metrics].mean().reset_index(),'pool_summary.csv')
paired(p,gr,'adaptive' if first else 'task',p.method.unique(),metrics,'pool')
print(len(d),'complete closed loops;',len(p),'pool rows;',int(d.failed.sum()),'diverged')
