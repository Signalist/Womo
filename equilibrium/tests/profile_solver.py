from time import perf_counter
from pathlib import Path
import json
import numpy as np
from scipy.linalg import cholesky_banded,cho_solve_banded
from propose import problem
from qualify import field,intervals
rows=[]
for ny in [12,24,36]:
    c,s,k=problem(ny,73953,'load')
    b=c.banded
    rho=np.random.default_rng(73953).uniform(.15,.7,c.n)
    base=1e-9+(1-1e-9)*rho**3
    tt=[]
    for i in range(48):
        a=base*c.maps[i]
        t=perf_counter()
        matrix=np.bincount(b.slots,b.coeff*a[b.element],minlength=np.prod(b.shape)).reshape(b.shape,order='F')
        t1=perf_counter()
        chol=cholesky_banded(matrix,lower=True,check_finite=False,overwrite_ab=True)
        t2=perf_counter()
        u=np.zeros_like(c.force)
        u[b.free]=cho_solve_banded((chol,True),c.force[b.free],check_finite=False)
        t3=perf_counter()
        state=c.response(i,rho,base,u)
        tt.append([t1-t,t2-t1,t3-t2,perf_counter()-t3])
    rows.append(dict(ny=ny,n=48,mean_seconds=np.mean(tt,axis=0).tolist(),roles=['assembly','factor','two triangular RHS','gradient and fields']))
print(rows)
Path('equilibrium/results/profile.json').write_text(json.dumps(rows,indent=2))
