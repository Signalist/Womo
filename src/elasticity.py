"""Small-strain plane stress on a 2:1 rectangle, unit thickness and unit solid E."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.ndimage import label

NU = .3
EMIN = 1e-9


@dataclass(frozen=True)
class Condition:
    seed: int
    center: float
    angle: float
    support: float
    volume: float

    @classmethod
    def draw(cls, seed):
        rng = np.random.default_rng(seed)
        return cls(seed, rng.uniform(.12,.88), rng.uniform(-1.25,1.25),
                   float(rng.choice([.5,.75,1.])), rng.uniform(.36,.54))

    def features(self):
        return np.array([self.center, self.angle/2.5, self.support, self.volume*2])


def q4():
    signs = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    d = np.array([[1,NU,0],[NU,1,0],[0,0,(1-NU)/2]]) / (1-NU**2)
    ke = np.zeros((8,8))
    for xi in [-1/np.sqrt(3),1/np.sqrt(3)]:
        for eta in [-1/np.sqrt(3),1/np.sqrt(3)]:
            gx = signs[:,0]*(1+signs[:,1]*eta)/2
            gy = signs[:,1]*(1+signs[:,0]*xi)/2
            b = np.zeros((3,8))
            b[0,::2], b[1,1::2] = gx, gy
            b[2,::2], b[2,1::2] = gy, gx
            ke += b.T @ d @ b / 4
    return ke


def edge_load(ny, center):
    """Exact linear-shape nodal integrals of a uniform traction patch of width 1/4."""
    lower, upper = max(0.,center-.125), min(1.,center+.125)
    y = np.arange(ny)/ny
    a = np.maximum(y,lower)
    b = np.minimum(y+1/ny,upper)
    width = np.maximum(0.,b-a)
    hi = width*((a+b)/2-y)*ny
    return (np.r_[width-hi,0]+np.r_[0,hi])/(upper-lower)


class Mesh:
    def __init__(self, ny, c, radius=None):
        nx = 2*ny
        self.ny,self.nx,self.c = ny,nx,c
        nodes = np.arange((ny+1)*(nx+1)).reshape(ny+1,nx+1)
        cells = np.stack((nodes[:-1,:-1],nodes[:-1,1:],nodes[1:,1:],nodes[1:,:-1]),axis=-1).reshape(-1,4)
        self.dofs = (2*cells[:,:,None]+np.arange(2)).reshape(-1,8)
        self.ke = q4()
        self.fixed_rows = np.arange(ny+1)/ny <= c.support+1e-12
        fixed = (2*nodes[self.fixed_rows,0,None]+np.arange(2)).ravel()
        self.free = np.setdiff1d(np.arange(2*nodes.size),fixed)
        self.force = np.zeros((nodes.size,2))
        self.weights = edge_load(ny,c.center)
        self.force[nodes[:,-1]] = self.weights[:,None]*[np.sin(c.angle),-np.cos(c.angle)]
        self.force = self.force.ravel()
        self.rhs = self.force[self.free]
        ix = np.full(self.force.size,-1,int)
        ix[self.free] = np.arange(len(self.free))
        dof = ix[self.dofs]
        i,j = np.broadcast_arrays(dof[:,:,None],dof[:,None,:])
        valid = (i>=0)&(j>=0)
        n = len(self.free)
        keys = (j[valid]*n+i[valid])
        unique,self.scatter = np.unique(keys,return_inverse=True)
        self.indices = (unique%n).astype(np.int32)
        self.indptr = np.r_[0,np.cumsum(np.bincount(unique//n,minlength=n))].astype(np.int32)
        self.slots = np.flatnonzero(valid)
        self.element = self.slots//64
        self.coeff = self.ke.ravel()[self.slots%64]
        coords = np.indices((ny,nx)).reshape(2,-1).T
        radius = radius if radius is not None else 1.6*ny/16
        dist = cKDTree(coords).sparse_distance_matrix(cKDTree(coords),radius,output_type='coo_matrix')
        H = sparse.csr_matrix((radius-dist.data,(dist.row,dist.col)),shape=dist.shape)
        self.H = (sparse.diags(1/np.asarray(H.sum(axis=1)).ravel()) @ H).tocsr()
        self.HT = self.H.T.tocsr()
        self.dv = np.asarray(self.H.sum(axis=0)).ravel()

    def solve(self, x, p=3., profile=None, tangent=None):
        start = perf_counter()
        rho = self.H @ x
        young = EMIN+(1-EMIN)*rho**p
        a = np.bincount(self.scatter,weights=self.coeff*young[self.element])
        K = sparse.csc_matrix((a,self.indices,self.indptr),shape=(len(self.free),)*2)
        assembled = perf_counter()
        lu = splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
        factored = perf_counter()
        u = np.zeros_like(self.force)
        u[self.free] = lu.solve(self.rhs)
        solved = perf_counter()
        ue = u[self.dofs]
        energy = ((ue @ self.ke)*ue).sum(axis=1)
        grad = self.HT @ (-p*(1-EMIN)*rho**(p-1)*energy)
        if profile is not None:
            profile.append([assembled-start,factored-assembled,solved-factored,perf_counter()-solved])
        state = self.force @ u, grad, u, rho, energy
        if tangent is None:
            return state
        dE = p*(1-EMIN)*rho**(p-1)*(self.H@tangent)
        product = np.zeros_like(u)
        np.add.at(product,self.dofs,(ue@self.ke)*dE[:,None])
        du = np.zeros_like(u)
        du[self.free] = lu.solve(-product[self.free])
        return state, du

    def connected(self, rho):
        # A four-neighbour graded-material path from each traction-patch edge-cell midpoint to a clamp.
        groups,_ = label(rho.reshape(self.ny,self.nx)>=.25)
        supported = np.unique(groups[self.fixed_rows[:-1],0])
        middle = (np.arange(self.ny)+.5)/self.ny
        loads = np.abs(middle-self.c.center)<=.125
        bearing = groups[loads,-1]
        return bool(bearing.size and np.all(np.isin(bearing,supported[supported>0])))


def oc(mesh,x,gradient,move=.2):
    root = x*np.sqrt(np.maximum(-gradient/mesh.dv,1e-30))
    low = np.maximum(.001,x-move)
    high = np.minimum(1.,x+move)
    # Bisect the positive scale, not a fixed range of Lagrange multipliers.
    target = mesh.c.volume*x.size
    upper = 1.
    def mapped(scale):
        return np.clip(scale*root,low,high)
    while mesh.dv @ mapped(upper) < target-1e-10:
        upper *= 2
    lower = 0.
    for _ in range(32):
        mid = (lower+upper)/2
        if mesh.dv @ mapped(mid)>target:
            upper=mid
        else:
            lower=mid
    return mapped(lower)


def volume_fit(mesh, x):
    low,high = -1.,1.
    for _ in range(36):
        shift = (low+high)/2
        trial = np.clip(x+shift,.001,1.)
        if mesh.dv @ trial > mesh.c.volume*len(x):
            high = shift
        else:
            low = shift
    return np.clip(x+low,.001,1.)
