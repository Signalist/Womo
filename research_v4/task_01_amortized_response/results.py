"""Independent paired comparisons. One observation per independent six-action goal."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

df=pd.read_csv('test.csv')
fields=['J','total','proposal','forward','response','opt','check','success','failed','energy','terminal','deadline_misses']
df.groupby(['hold','horizon','method'])[fields].mean().to_csv('summary.csv')
selected=json.loads(Path('selection.json').read_text())['selected']
rows=[]
for (hold,h),g in df.groupby(['hold','horizon']):
    expected=set(range(650400,650432))
    assert len(g)==len(expected)*5 and set(g.seed)==expected
    J=g.pivot(index='seed',columns='method',values='J')
    times=g.pivot(index='seed',columns='method',values='total')
    frac=g.pivot(index='seed',columns='method',values='response')
    ids=np.random.default_rng(4401).integers(len(J),size=(5000,len(J)))
    for m in J:
        j=(J[m]-J.exact).to_numpy()
        difference=(times[m]-times.exact).to_numpy()
        lower,upper=np.quantile(j[ids].mean(1),[.025,.975])
        tlo,thi=np.quantile(difference[ids].mean(1),[.025,.975])
        margin=max(.0002,.05*J.exact.mean())
        rows.append(dict(hold=hold,horizon=h,method=m,selected=selected[f'{hold}/{h}']==m,
                         delta_j=j.mean(),lo=lower,hi=upper,margin=margin,passes=upper<=margin,
                         delta_ms=difference.mean(),ms_lo=tlo,ms_hi=thi,
                         response_fraction=frac[m].mean()/times[m].mean()))
pd.DataFrame(rows).to_csv('paired.csv',index=False)
old=Path('../../research_v3/path_01_budgeted_planning/correction.jsonl')
def read(path):return [json.loads(line) for line in path.open() if line.strip()]
historical={(r['seed'],r['hold']):r for r in read(old) if r['method']=='gn'}
matches=[]
for r in read(Path('historical_replay.jsonl')):
    p=historical[r['seed'],r['hold']]
    matches.append(dict(seed=r['seed'],hold=r['hold'],prior_J=p['J'],J=r['J'],delta=r['J']-p['J'],
                        max_action_diff=np.max(np.abs(np.array(r['actions'])-np.array(p['actions']))),
                        successes=int(r['success']),late=sum(x['late'] for x in r['steps'])))
pd.DataFrame(matches).to_csv('historical_compare.csv',index=False)
print('paired goals',len(df),'historical matches',len(matches))

