import gzip,json
import numpy as np,pandas as pd
from pathlib import Path
cfg=json.loads(Path('config.json').read_text())
def save(d,p):d.to_csv(p,index=False,float_format='%.10g')
def ci(v):
    g=np.random.default_rng(30113);v=np.array(v)
    vals=v[g.integers(len(v),size=(3000,len(v)))].mean(1)
    return dict(delta=v.mean(),lo=np.quantile(vals,.025),hi=np.quantile(vals,.975))
for stage in ['test','edge']:
    m=pd.read_csv(stage+'.csv')
    group=['seed','family','variant','method'];rows=[]
    with gzip.open(stage+'_trace.jsonl.gz','rt') as h:
        batch=[]
        for l in h:
            r=json.loads(l);batch.append(r)
            if len(batch)<32:continue
            assert [v['q'] for v in batch]==list(range(1,33)) and batch[0]['id']==0 and len({v['id'] for v in batch})==32
            assert all(abs(sum(v['after'])-1)<1e-7 and len(v['observed'])==15 for v in batch)
            must=next((i for i in range(32) if all(v['correct'] for v in batch[i:])),None)
            rows.append(dict(**{k:r[k] for k in group},reached=must is not None,q_if_reached=must+1 if must is not None else np.nan,
                             restricted_q=must+1 if must is not None else 32,cost=batch[must if must is not None else -1]['cumulative_cost'],first_informative=next((v['q'] for v in batch if v['changed']),33),ever_wrong=any(v['wrong'] for v in batch)))
            batch=[]
        assert not batch
    end=pd.DataFrame(rows)
    assert len(m)==len(end)*6 and not m.duplicated(group+['q']).any()
    by=['family','variant','method','q']
    save(m.groupby(by)[['correct','wrong','unique','reject','free','forced','cumulative_cost','select_s']].mean().reset_index(),stage+'_summary.csv')
    save(end,stage+'_attainment.csv')
    save(end.groupby(by[:-1])[['reached','restricted_q','q_if_reached','cost','first_informative','ever_wrong']].mean().reset_index(),stage+'_attainment_summary.csv')
    effects=[]
    for dat,cols,keys in [(m,['correct','wrong','forced'],['family','variant','q']),(end,['restricted_q','cost','reached'],['family','variant'])]:
        for ind,b in dat.groupby(keys):
            for col in cols:
                p=b.pivot(index='seed',columns='method',values=col).astype(float)
                for other in p.columns.drop('adaptive'):
                    effects.append(dict(**dict(zip(keys,ind)),other=other,metric=col,**ci(p.adaptive-p[other])))
    save(pd.DataFrame(effects),stage+'_paired.csv');print(stage,len(end),len(m))
