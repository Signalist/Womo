import json
from time import perf_counter
from pathlib import Path
import numpy as np
from material import Catalogue,efficient_full
from energy import tail
from qualify import risk
from loop import connection
from validation import Validator
from holdout import ROOT,dataset,lift
from propose import problem
rows=[]
for seed in range(87000,87016):
    x=np.random.default_rng(seed).uniform(.2,.8,288)
    for amplitude in [.25,.85,2.]:
        c=Catalogue(12,seed,48,amplitude=amplitude)
        c.enable_band()
        _,allj=efficient_full(c,x,1)
        for k in [1,6,48]:
            j,g,active,mem,d=tail(c,x,k)
            assert abs(j/risk(allj,k)-1)<1e-8
            rows.append(dict(seed=seed,amp=amplitude,k=k,solves=d['used'],seconds=d['seconds'],amb=d['ambiguous']))
Path('equilibrium/results/failure.json').write_text(json.dumps(rows))
binary=[]
for i in range(128):
    seed=82000+i
    row=json.loads((ROOT/f'{seed}.json').read_text())
    z=np.load(ROOT/f'{seed}.npz')
    c,s,k=problem(24,seed,dataset(i))
    val=Validator(24,s)
    for kind in ['working','galerkin','learn']:
        y=z[kind+'48']
        solid=(y>=.5).astype(float)
        t=perf_counter()
        j=risk(val.band_values(lift(solid),c.maps,c.Z),k)
        binary.append(dict(seed=seed,kind=kind,connect=connection(solid,12,s),volume=solid.mean(),
                           risk=j,ratio=j/row['target'],seconds=perf_counter()-t))
    if i%16==15:
        print(seed,flush=True)
Path('equilibrium/results/binary.json').write_text(json.dumps(binary))
