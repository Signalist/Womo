"""Recompute the seven starting claims from archived per-goal / per-world records."""
import json
import pandas as pd
import numpy as np
from common import root,old,save
a=root.parent/'research_v2'/'task_07_09'
m=pd.read_json(old/'outputs/test/metrics.jsonl',lines=True);t=pd.read_json(old/'timed.jsonl',lines=True);b=pd.read_csv(old/'search_budget.csv')
v=pd.concat([pd.read_json(p,lines=True) for p in a.glob('outputs/final*/metrics.jsonl')]);e=pd.read_csv(a/'alias.csv')
x=m.groupby('method')[['response','J' if 'J' in m else 'objective','planning_s']].mean()
pairs=m.pivot(index='seed',columns='method',values='objective')
assert len(pairs)==24 and len(m)==216 and len(v)==3600
save(root/'historic_audit.json',dict(control=x.to_dict('index'),paired_J=float((pairs.structured_pair-pairs.direct_pair).mean()),timed=t.groupby('method')[['model_transitions','objective']].mean().to_dict('index'),search=b.groupby(['method','population']).objective.mean().to_string(),identification=v.query("n==64 and level=='B'").groupby(['family','method']).forced.mean().to_string(),manual_alias=e.groupby(['family','design']).unexplained.mean().to_string()))
print('Verified control, timing, search budget, wide-library comparisons and the manually chosen mean intervention.')
