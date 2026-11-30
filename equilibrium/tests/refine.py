import json
from pathlib import Path
from time import perf_counter
import numpy as np
from holdout import ROOT,dataset
from propose import problem
from validation import Validator
from qualify import risk
from scipy.ndimage import label
rows=[]
for i in range(16):
    seed=82000+i
    r=json.loads((ROOT/f'{seed}.json').read_text())
    z=np.load(ROOT/f'{seed}.npz')
    for ny in ([24,36] if i in [0,2,4,6] else [24]):
        c,s,k=problem(ny,seed,dataset(i))
        v=Validator(ny,s)
        mult=ny//12
        for kind in ['working','learn','galerkin']:
            key=kind+'48'
            rho=z[key].reshape(12,24).repeat(mult,0).repeat(mult,1).ravel()
            t=perf_counter()
            values=v.fast_values(rho,c.maps,c.Z)
            err=float(max(abs(values/z['values_'+key]-1)))
            j=risk(values,k)
            if ny==24:
                assert err<1e-6,(i,err)
            rows.append(dict(i=i,kind=kind,ny=ny,risk=j,target=r['target'],max_relative=err,seconds=perf_counter()-t))
    print(seed,flush=True)
Path('equilibrium/results/refine.json').write_text(json.dumps(rows))
