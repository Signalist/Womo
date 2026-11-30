"""Uniform-grid Darcy reference and a 32-member disjoint strip catalogue."""
import hashlib
import numpy as np
from scipy.linalg import solveh_banded
from skfem import Basis,ElementQuad1,MeshQuad,asm
from service import darcy

N = 32
K = 8
WEAK = .35
DELTA = 1/WEAK-1
GRID = [1.04,1.08,1.12,1.16,1.20,1.24]
Y,X = np.indices((N,N))
STRIPS = np.arange(N)[:,None,None]==X
MAPS = np.where(STRIPS,WEAK,1.)
BAND = Y//8
group_id = BAND*20+(X+np.array([0,1,2,0])[BAND])//3
_,GROUP = np.unique(group_id,return_inverse=True)
GROUP = GROUP.ravel()
G = int(GROUP.max())+1
COLUMNS = [np.unique(X.ravel()[GROUP==i]) for i in range(G)]

def specimen(raw,core,i,dev=False):
    z = 12+11*i
    y = 40+64*(i%4)
    x = 64+64*((i//4)%4)
    if core=='berea':
        z += 2 if dev else 8
        factor = 2
        solid_label = 1
    else:
        z,y,x = 2*z+16,2*y+16,2*x+16
        factor = 3
        solid_label = 0
    cut = raw[z,y:y+N*factor,x:x+N*factor]
    mat = .2+1.8*(cut==solid_label).reshape(N,factor,N,factor).mean(axis=(1,3))
    return mat,dict(zyx=[z,y,x],sha256=hashlib.sha256(cut.tobytes()).hexdigest())

class Pressure:
    def __init__(self):
        nodes = np.arange((N+1)**2).reshape(N+1,N+1)
        cells = np.stack([nodes[:-1,:-1],nodes[:-1,1:],nodes[1:,1:],nodes[1:,:-1]],axis=-1)
        self.dofs = cells.reshape(-1,4)
        self.free = nodes[1:-1,1:-1].flatten()
        compressed = np.full(nodes.size,-1)
        compressed[self.free] = np.arange(len(self.free))
        row = np.broadcast_to(compressed[self.dofs][:,:,None],(N*N,4,4))
        col = np.broadcast_to(compressed[self.dofs][:,None,:],row.shape)
        valid = (row>=col)&(col>=0)
        self.element,self.local_i,self.local_j = np.where(valid)
        self.weights = darcy.LOCAL[self.local_i,self.local_j]
        self.indices = ((row-col)*len(self.free)+col)[valid]
        self.shape = (N+1,len(self.free))
        self.force = np.bincount(self.dofs.ravel(),minlength=nodes.size)/(4*N*N)
        self.rhs = self.force[self.free]

    def solve(self,a):
        data = np.bincount(self.indices,weights=self.weights*a.ravel()[self.element],
                           minlength=np.prod(self.shape)).reshape(self.shape)
        u = np.zeros(self.force.size)
        u[self.free] = solveh_banded(data,self.rhs,lower=True,check_finite=False)
        values = u[self.dofs]
        en = a.ravel()*np.einsum('ei,ij,ej->e',values,darcy.LOCAL,values)
        c = float(self.force@u)
        assert en.min()>-1e-15 and abs(en.sum()-c)<2e-12
        return c,en

class Reference(darcy.Audit):
    def __init__(self):
        mesh = MeshQuad.init_tensor(np.linspace(0,1,N+1),np.linspace(0,1,N+1))
        self.b = Basis(mesh,ElementQuad1(),intorder=4)
        xy = np.floor(N*mesh.p[:,mesh.t].mean(axis=1)).astype(int)
        self.cell = xy[1]*N+xy[0]
        self.free = np.setdiff1d(np.arange(self.b.N),self.b.get_dofs().all())
        self.f = asm(darcy.unit_source,self.b)[self.free]

def tail(a):
    return float(np.partition(a,-K)[-K:].mean())
