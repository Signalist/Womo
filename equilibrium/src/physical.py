"""Discrete load ports and statically admissible element coordinates."""
from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from elasticity import Mesh,Condition,EMIN,edge_load,oc


class Elastic:
    def __init__(self, ny, volume=.43, support=1.):
        self.mesh=Mesh(ny,Condition(0,.5,0.,support,volume))
        self.ny=ny
        self.n=2*ny**2
        self.volume=volume
        self.ports=self.port_loads()
        eig,V=np.linalg.eigh(self.mesh.ke)
        self.strain=V[:,eig>1e-9]*np.sqrt(eig[eig>1e-9])
        self.factorizations=0
        self.right_sides=0

    def port_loads(self):
        n=self.ny
        nodes=np.arange((n+1)*(2*n+1)).reshape(n+1,2*n+1)
        ports=np.zeros((nodes.size,2,4))
        ports[nodes[:,-1],1,0]=-edge_load(n,.8)
        ports[nodes[:,-1],0,1]=edge_load(n,.22)
        ports[nodes[-1,:],1,2]=-edge_load(2*n,.45)
        ports[nodes[0,:],0,3]=edge_load(2*n,.68)
        return ports.reshape(-1,4)

    def solve(self,x,Z):
        m=self.mesh
        rho=m.H@x
        young=EMIN+(1-EMIN)*rho**3
        vals=np.bincount(m.scatter,weights=m.coeff*young[m.element])
        K=sparse.csc_matrix((vals,m.indices,m.indptr),shape=(len(m.free),)*2)
        lu=splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
        f=self.ports@Z
        u=np.zeros_like(f)
        u[m.free]=lu.solve(f[m.free])
        strain=np.einsum('eil,ik->ekl',u[m.dofs],self.strain,optimize=True)
        energy=(strain*strain).sum(axis=(1,2))
        g=-3*(1-EMIN)*(m.HT@(rho**2*energy))
        self.factorizations+=1
        self.right_sides+=Z.shape[1]
        return float((f*u).sum()),g,young[:,None,None]*strain,u

    def balance_error(self,q,Z):
        f=self.ports@Z
        assembled=np.zeros_like(f)
        np.add.at(assembled,self.mesh.dofs,np.einsum('ekl,ik->eil',q,self.strain))
        free=self.mesh.free
        return np.linalg.norm((assembled-f)[free])/np.linalg.norm(f[free])

    def path(self,Z,x,steps):
        Js=[]
        start=perf_counter()
        for it in range(steps):
            J,g,q,u=self.solve(x,Z)
            Js.append(J)
            if it+1<steps:
                x=oc(self.mesh,x,g)
        return x, q, u, np.array(Js),perf_counter()-start


def task(seed,rank):
    rng=np.random.default_rng(seed)
    Z=rng.normal(size=(4,rank))
    Z/=np.linalg.norm(Z)
    return Z
