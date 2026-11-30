"""Tune comparable observer families on validation only; no formal data read."""
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import pandas as pd
from evaluate import run
from world import SYSTEMS

def candidates():
    for s in SYSTEMS:
        for qx in (.004,.016):
            yield s,'frozen',dict(qx=qx)
            for q in (.015,.055,.12):
                yield s,'joint',dict(qx=qx,q=q)
                for beta in (.25,.65):
                    yield s,'partial',dict(qx=qx,q=q,beta=beta)
                yield s,'info',dict(qx=qx,q=q)
            for window,tau in itertools.product((8,16),(.018,.05)):
                yield s,'profile',dict(qx=qx,window=window,tau=tau)

def score(c):
    s,m,cfg=c
    df=run(s,'val',m,0,cfg)
    return dict(system=s,method=m,config=json.dumps(cfg,sort_keys=True),
                hidden=df[df.h==4].hidden.mean(),preshift=df[df.h==4].initial_hold.mean())

if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool: scores=list(pool.map(score,candidates()))
    df=pd.DataFrame(scores)
    df.to_csv('results/selection.csv',index=False)
    best=df.loc[df.groupby(['system','method']).hidden.idxmin()]
    cfg={s:{r.method:json.loads(r.config) for _,r in best[best.system==s].iterrows()} for s in SYSTEMS}
    Path('configs/selected.json').write_text(json.dumps(cfg,indent=2))
