import json
import numpy as np
import pandas as pd
from audit import episode,select,goal

rows=pd.read_csv('test.csv')
u,t,_=goal(650099,'burgers',3)
for m in rows.method.unique():select(u,t[:3],3,m)
for r in rows.itertuples():
    current=episode(r.seed,r.hold,r.horizon,r.method)
    np.testing.assert_allclose(current['J'],r.J,atol=1e-14,rtol=0)
    np.testing.assert_allclose(json.loads(current['actions']),json.loads(r.actions),atol=1e-13,rtol=0)
    assert r.success==current['success'] and r.failed==current['failed']
print('Independent replay matched all actions and costs for',len(rows),'closed-loop rows')

