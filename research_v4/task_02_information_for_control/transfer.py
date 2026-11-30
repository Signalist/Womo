"""Secondary replication of observation value on a pre-specified signed goal family.

No method changes. This does not reopen the primary GO decision.
"""
import csv
import gzip
import json
from math import isclose
import numpy as np
import pandas as pd
from experiment import cfg,episode

methods=['passive','prior_ce','dual','dual_blind_first','fixed','oracle']
for m in methods:episode(709001,'B','dev',m)
start,count=cfg['transfer']
with gzip.open('transfer_trace.jsonl.gz','xt') as log,open('transfer.csv','x') as f:
    writer=None
    for s in range(start,start+count):
        first={}
        for m in np.roll(methods,s%len(methods)):
            r,trace=episode(s,'B','transfer',str(m))
            if writer is None:writer=csv.DictWriter(f,r);writer.writeheader()
            writer.writerow(r);log.write(json.dumps(trace,separators=(',',':'))+'\n')
            first[m]=trace['trace'][0]['action']
        assert isclose(first['dual'],first['dual_blind_first'])
df=pd.read_csv('transfer.csv')
results=[]
for m,b in [('passive','prior_ce'),('dual','dual_blind_first'),('dual','passive'),('dual','fixed')]:
    panel=df.pivot(index='seed',columns='method',values='J')
    delta=(panel[m]-panel[b]).to_numpy()
    idx=np.random.default_rng(4401).integers(count,size=(5000,count))
    lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
    results.append(dict(method=m,other=b,J=panel[m].mean(),other_J=panel[b].mean(),delta=delta.mean(),lo=lo,hi=hi))
pd.DataFrame(results).to_csv('transfer_paired.csv',index=False)
print('Independent sign-changing B targets',len(df))

