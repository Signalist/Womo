"""Re-evaluate row zero with published pyEDGE CPU kernels and an independent scikit-fem assembly."""
import ast
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from skfem import MeshQuad, Basis, ElementVector,ElementQuad1, BilinearForm, asm
from skfem.helpers import ddot,sym_grad,trace

root=Path('sources/OAT').resolve()
sys.path.insert(0,str(root))
from pyEDGE.geom.CPU._mesh import StructuredMesh2D
from pyEDGE.stiffness.CPU._FEA import StructuredStiffnessKernel,StiffnessKernel
from pyEDGE.solvers.commons import Solver

# CPU solver module eagerly imports CHOLMOD for another solver; execute only
# the upstream SPSOLVE class unchanged, with its three real dependencies.
path=root/'pyEDGE/solvers/CPU/_solvers.py'
cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='SPSOLVE')
exec(compile(ast.Module(body=[cls],type_ignores=[]),str(path),'exec'),globals())

@BilinearForm
def isotropic(u,v,w):
    a,b=sym_grad(u),sym_grad(v)
    return w.E*(.75*ddot(a,b)+.375*trace(a)*trace(b))

start=time.perf_counter()
row=next(pq.ParquetFile('sources/open_sample.parquet').iter_batches(batch_size=1)).to_pylist()[0]
binary=np.asarray(Image.open(BytesIO(row['topology']['bytes'])))>0
ny,nx=binary.shape
E=binary.astype(float)+1e-6
bc,loads=np.asarray(row['boundary conditions']),np.asarray(row['loads'])
mesh=StructuredMesh2D(nx,ny,1.,1.)
kernel=StructuredStiffnessKernel(mesh)
tree=cKDTree(mesh.nodes)
fixed=(2*tree.query(bc[:,:2])[1][:,None]+np.arange(2))[bc[:,2:]==1]
kernel.set_constraints(fixed)
rhs=np.zeros(2*len(mesh.nodes))
np.add.at(rhs,(2*tree.query(loads[:,:2])[1][:,None]+np.arange(2)),loads[:,2:])
rhs[fixed]=0.
kernel.set_rho(E.ravel())
u,res=SPSOLVE(kernel).solve(rhs,E.ravel())
author=float(rhs@u)

m=MeshQuad.init_tensor(np.linspace(0,1,nx+1),np.linspace(0,1,ny+1))
b=Basis(m,ElementVector(ElementQuad1()),intorder=3)
coords=m.p[:,m.t].mean(axis=1)
# pyEDGE counter = ix*ny + iy; RunComplianceTest passes image.ravel().
E_ref=E.ravel()[(coords[0]*nx).astype(int)*ny+(coords[1]*ny).astype(int)]
K=asm(isotropic,b,E=E_ref[:,None])
f=np.zeros(b.N)
free=np.ones(b.N,bool)
for px,py,dx,dy in bc:
    loc=np.flatnonzero(np.isclose(m.p[0],px)&np.isclose(m.p[1],py)).item()
    free[b.nodal_dofs[np.array([dx,dy],bool),loc]]=False
for px,py,fx,fy in loads:
    loc=np.flatnonzero(np.isclose(m.p[0],px)&np.isclose(m.p[1],py)).item()
    f[b.nodal_dofs[:,loc]] += [fx,fy]
ur=spsolve(K[free][:,free].tocsc(),f[free])
independent=float(ur@f[free])
out=dict(row=0,nx=nx,ny=ny,nonzero_fraction=float(binary.mean()),target_volume=row['volume fraction'],
    supports=len(bc),loads=len(loads),author_cpu=author,independent=independent,relative_error=abs(author/independent-1),
    residual=float(res),seconds_after_import=time.perf_counter()-start)
print(json.dumps(out,indent=2))
assert out['relative_error']<1e-7 and res<1e-6
Path('results/opento.json').write_text(json.dumps(out,indent=2))
