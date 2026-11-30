"""Replay one expensive Boussinesq actuator point; do not write into its source tree."""
import json
import sys
from time import perf_counter
import numpy as np
from inputs import HERE,TRANS,rb_path,digest

sys.path.insert(0,str(TRANS/'continuation/src'))
from native_frontier import Resident
from high_cases import REGIMES,case
from native_rb import _library

env,j=0,17
h=[2,4,8,12,16,24,32]
start=perf_counter()
solver=Resident((48,36,1/192),*REGIMES[env])
prep=perf_counter()-start
start=perf_counter()
_,fields,diag=solver.integrate(case(env,j),j,h)
secs=perf_counter()-start
with np.load(rb_path(env)) as f:
    expected=f['fields'][j]
    d=f['diag'][j]
np.testing.assert_allclose(fields,expected,rtol=2e-8,atol=5e-10)
np.testing.assert_allclose(diag,d,rtol=2e-8,atol=5e-10)
fpath=TRANS/'continuation/runs/high_confirm/dedalus_0_17.npz'
with np.load(fpath) as f:
    independent=f['diag'][:,1]
out=dict(env=env,j=j,parameters=case(env,j).tolist(),setup_s=prep,integrate_s=secs,h=h,
         native_library=_library,library_sha256=digest((TRANS/'.cache'/_library).read_bytes()),
         max_abs_field=float(np.max(abs(fields-expected))),max_abs_diagnostic=float(np.max(abs(diag-d))),
         reproduced_heat=diag[:,1].tolist(),independent_dedalus_heat=independent.tolist(),
         dedalus_sha256=digest(fpath.read_bytes()))
(HERE/'integration.json').write_text(json.dumps(out,indent=2)+'\n')
print('Reintegrated',env,j,secs,out['max_abs_field'])
