import json
from pathlib import Path
import numpy as np
import pandas as pd
from stats import interval
cfg=json.loads(Path('config.json').read_text())
def read(pattern,file):
    return pd.concat([pd.read_json(d/file,lines=True) for d in sorted(Path('outputs').glob(pattern))],ignore_index=True)
def save(df,name):
    df.to_csv(name,index=False,float_format='%.10g')
m=read('final*','metrics.jsonl');t=read('final*','trace.jsonl');c=read('final*','cost.jsonl')
e=read('edge*','metrics.jsonl')
keys=['family','level','seed','method'];groups=['family','level','method','n']
assert len(m)==3600 and len(t)==19200 and len(c)==120 and len(e)==72
assert not m.duplicated(keys+['n']).any() and m.groupby(groups).size().eq(20).all()
assert set(m.seed)==set(cfg['final_seeds']) and not set(m.seed)&set(cfg['dev_seeds'])
for _,b in t.groupby(keys):
    ids=sum(b.sort_values('n').new_ids.tolist(),[])
    assert ids[:8]==list(range(8)) and len(set(ids))==128 and min(ids)>=0 and max(ids)<256
    assert all(len(v)==6 for v in b.coef)
assert c.actual_solver_calls.between(128,256).all()
for col in ['free','forced','parameter','total_s','weak_s','fit_s','query_s','acquire_s']:
    assert np.isfinite(m[col]).all()
summary=['free','forced','parameter','parameter_l2','exact_support','unexplained','model_inadequate','false_terms','missing','fill_distance','information_min_eigenvalue','query_s','weak_s','fit_s','acquire_s','total_s','failed']
save(m.groupby(groups)[summary].mean().reset_index(),'means.csv')
records=[]
for (f,l,n),b in m.groupby(['family','level','n']):
    for col in ['free','forced','parameter','parameter_l2','exact_support','total_s']:
        p=b.pivot(index='seed',columns='method',values=col).astype(float)
        for other in p.columns.drop('adaptive'):
            records.append(dict(family=f,level=l,n=n,metric=col,other=other,**interval(p.adaptive-p[other])))
save(pd.DataFrame(records),'paired.csv')
reach=[]
for key,b in m.sort_values('n').groupby(keys):
    ok=b[(b.free<=.02)&(b.forced<=.02)]
    reach.append(dict(zip(keys,key),reached=bool(len(ok)),first_n=int(ok.n.iloc[0]) if len(ok) else np.nan,first_cost=float(ok.total_s.iloc[0]) if len(ok) else np.nan,censored_cost=float(b.total_s.iloc[-1])))
save(pd.DataFrame(reach),'quality.csv')
save(e.groupby(['family','method','variant'])[['free','forced','parameter','parameter_l2','exact_support','total_s','failed']].mean().reset_index(),'edge.csv')
termstats=[]
for key,b in t.sort_values('n').groupby(keys):
    fam,lvl,seed,method=key
    actual=m[(m.family==fam)&(m.level==lvl)&(m.seed==seed)&(m.method==method)].iloc[0].truth
    true=set(np.flatnonzero(actual[:6]))
    for n in cfg['budgets']:
        hist=b[b.n<=n]
        recent=np.array(hist.tail(4).coef.tolist())
        wrong_add=sum(len(set(add)-true) for add in hist.added)
        termstats.append(dict(zip(keys,key),n=n,added_false_events=wrong_add,removal_events=sum(hist.removed.map(len)),
                              structure_changes=sum((hist.added.map(len)+hist.removed.map(len))>0),recent_coef_sd_l2=np.linalg.norm(recent.std(0)),
                              selected=','.join(map(str,hist.iloc[-1].selected)),expanded=bool(hist.iloc[-1].gate)))
save(pd.DataFrame(termstats),'structure.csv')
print('Verified independent configurations, shared initial sets and budgets.',len(m),len(t),len(e),int(c.actual_solver_calls.sum()),int(c.equivalent_calls.sum()))
