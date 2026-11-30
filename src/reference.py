"""Independent Q1 vector basis, quadrature, assembly and Dirichlet solve in scikit-fem."""
import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import MeshQuad, Basis, ElementVector, ElementQuad1, BilinearForm, asm
from skfem.helpers import ddot, sym_grad, trace


@BilinearForm
def elastic(u,v,w):
    e, t = sym_grad(u), sym_grad(v)
    return w.young*(ddot(e,t)/1.3 + .3/(1-.3**2)*trace(e)*trace(t))


class Reference:
    def __init__(self, ny, c):
        nx=2*ny
        mesh=MeshQuad.init_tensor(np.linspace(0,2,nx+1),np.linspace(0,1,ny+1))
        self.basis=Basis(mesh,ElementVector(ElementQuad1()),intorder=3)
        mid=mesh.p[:,mesh.t].mean(axis=1)
        self.cell=(mid[1]*ny).astype(int)*nx+(mid[0]*ny).astype(int)
        fixed=mesh.nodes_satisfying(lambda x: np.isclose(x[0],0)&(x[1]<=c.support+1e-12))
        self.free=np.setdiff1d(np.arange(self.basis.N),self.basis.nodal_dofs[:,fixed])
        self.force=np.zeros(self.basis.N)
        right=mesh.nodes_satisfying(lambda x: np.isclose(x[0],2))
        right=right[np.argsort(mesh.p[1,right])]
        self.lookup=self.basis.nodal_dofs[:,np.lexsort((mesh.p[0],mesh.p[1]))].T.ravel()
        # Integrate each hat on the clipped physical patch using two Gauss points.
        start=max(0.,c.center-.125)
        end=min(1.,c.center+.125)
        for j,(n0,n1) in enumerate(zip(right,right[1:])):
            lo=max(start,j/ny)
            hi=min(end,(j+1)/ny)
            if hi<=lo:
                continue
            for s in [-1/np.sqrt(3),1/np.sqrt(3)]:
                t=((hi+lo)/2+(hi-lo)*s/2)*ny-j
                for node,b in [(n0,1-t),(n1,t)]:
                    vec=np.array([np.sin(c.angle),-np.cos(c.angle)])
                    self.force[self.basis.nodal_dofs[:,node]]+=b*vec*(hi-lo)/2/(end-start)

    def solve(self,rho):
        young=1e-9+(1-1e-9)*rho[self.cell]**3
        K=asm(elastic,self.basis,young=young[:,None])
        u=np.zeros_like(self.force)
        u[self.free]=spsolve(K[self.free][:,self.free].tocsc(),self.force[self.free])
        return float(u@self.force),u[self.lookup]
