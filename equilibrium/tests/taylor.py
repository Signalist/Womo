import json
from pathlib import Path
import numpy as np
from propose import problem
from energy import tail
from validation import Validator
from qualify import risk
rows=[]
for t in range(12):
    seed=71300+t
    family=['iid','load','clamp','localized'][t%4]
    c,s,k=problem(12,seed,family)
    rng=np.random.default_rng(seed)
    x=rng.uniform(.26,.66,c.n)
    dx=rng.uniform(-1.,1.,c.n)
    j,g,a,mem,d=tail(c,x,k)
    v=Validator(12,s)
    def objective(y):
        return risk(v.band_values(c.modulus(y)[0],c.maps,c.Z),k)
    errors=[]
    for h in [1e-3,3e-4,1e-4]:
        fd=(objective(x+h*dx)-objective(x-h*dx))/(2*h)
        errors.append(float(abs(fd-g@dx)/max(1.,abs(fd))))
    assert errors[-1]<5e-6,(seed,errors)
    phi=a[0].state.strain
    q=a[0].state.flux
    local=c.sys.strain@q
    f=c.force.copy()
    for jcol in range(f.shape[1]):
        f[:,jcol]-=np.bincount(c.sys.mesh.dofs.ravel(),local[:,:,jcol].ravel(),minlength=len(f))
    fixed=np.setdiff1d(np.arange(len(f)),c.sys.mesh.free)
    support_force=np.zeros_like(f)
    support_force[fixed]=-f[fixed]
    resultant=(support_force+c.force).reshape(-1,2,f.shape[1]).sum(axis=0)
    balance=float(np.linalg.norm(resultant)/np.linalg.norm(c.force))
    assert balance<1e-9
    rows.append(dict(seed=seed,errors=errors,force_balance=balance))
Path('equilibrium/results/taylor.json').write_text(json.dumps(rows))
print('12 independent finite-difference gradients and reaction sums')
