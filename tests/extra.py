import json
import subprocess
from time import perf_counter
from pathlib import Path

import numpy as np
from elasticity import Condition,Mesh
from ranking import kernel,cross

m=Mesh(16,Condition.draw(1000))
rng=np.random.default_rng(1877)
x=rng.uniform(.3,.7,512)
v=rng.uniform(-.5,.5,512)
(_,_,u,_,_),du=m.solve(x,tangent=v)
h=1e-4
difference=(m.solve(x+h*v)[2]-m.solve(x-h*v)[2])/(2*h)
tangent_err=float(np.linalg.norm(difference-du)/np.linalg.norm(du))
a=rng.uniform(0,.3,(4,6))
b=rng.uniform(0,.3,(5,6))
d=rng.uniform(-.5,.5,b.shape)
kernel_err=float(np.max(np.abs(cross(a,b,d)-(kernel(a,b+h*d)-kernel(a,b-h*d))/(2*h))))
assert max(tangent_err,kernel_err)<1e-6
cold=[]
for rep in range(3):
    for method in ['r0','response0']:
        t=perf_counter()
        out=subprocess.run(['python','src/deploy.py',method],capture_output=True,text=True,check=True)
        cold.append(dict(method=method,total_s=perf_counter()-t,**json.loads(out.stdout)))
Path('results/cold.json').write_text(json.dumps(dict(tangent_error=tangent_err,kernel_error=kernel_err,cold=cold),indent=2))
