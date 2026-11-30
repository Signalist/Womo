import gzip
import json
import numpy as np
from experiment import episode,METHODS

for m in METHODS:episode(709001,'B','dev',m)
for stage in ['test','outside','transfer']:
    checked=0
    with gzip.open(stage+'_trace.jsonl.gz','rt') as f:
        for line in f:
            old=json.loads(line)
            row,new=episode(old['seed'],old['group'],stage,old['method'])
            for a,b in zip(new['trace'],old['trace']):
                # All policy inputs, model probabilities and simulated observations.
                for k in ['prior_states','before','after','observed','action','prediction','step_cost','choices']:
                    np.testing.assert_allclose(a[k],b[k],rtol=1e-12,atol=1e-12)
                assert a['probe']==b['probe'] and a['reason']==b['reason']
            np.testing.assert_allclose(row['J'],old['result']['J'],atol=1e-14,rtol=0)
            checked+=1
    print(stage,checked,'episodes reproduced incl. observations, actions and costs')

