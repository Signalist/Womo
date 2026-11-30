"""Finite catalogues of spatial modulus variation in a synthetic material specimen."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from banded import Banded
from physical import Elastic,task
from elasticity import EMIN


@dataclass
class State:
    index: int
    value: float
    grad: np.ndarray
    strain: np.ndarray
    flux: np.ndarray
    work: np.ndarray


class Catalogue:
    def __init__(self,ny,seed,count=48,amplitude=.85,rank=1,support=1.,volume=.43):
        self.sys=Elastic(ny,volume,support)
        self.seed=seed
        self.n=self.sys.n
        self.Z=task(seed,rank)
        self.force=self.sys.ports@self.Z
        self.maps=self.patterns(ny,seed,count,amplitude)
        self.banded=None
        self.solves=0
        self.rhs=0

    @staticmethod
    def patterns(ny,seed,count,amp):
        y,x=np.indices((ny,2*ny),dtype=float)
        x=(x+.5)/(2*ny)
        y=(y+.5)/ny
        # Coherent and shorter spatial fluctuations of production modulus.
        modes=np.stack([np.cos(np.pi*x),np.cos(np.pi*y),np.cos(2*np.pi*x)*np.cos(np.pi*y),
                        np.sin(2*np.pi*x)*np.cos(2*np.pi*y),np.cos(3*np.pi*y)*np.cos(np.pi*x),
                        np.cos(3*np.pi*x)*np.sin(2*np.pi*y)]).reshape(6,-1)
        rng=np.random.default_rng(seed+800000)
        z=rng.normal(size=(count,len(modes)))
        z/=np.linalg.norm(z,axis=1,keepdims=True)
        return np.exp(amp*(z@modes))

    def modulus(self,x):
        rho=self.sys.mesh.H@x
        return rho,EMIN+(1-EMIN)*rho**3

    def enable_band(self):
        m=self.sys.mesh
        node=np.arange(self.force.shape[0]//2).reshape(self.sys.ny+1,-1).T.ravel()
        order=(2*node[:,None]+np.arange(2)).ravel()
        self.banded=Banded(m.dofs,m.ke,m.free,len(self.force),order)

    def displacement(self,young):
        m=self.sys.mesh
        if self.banded is not None:
            u=self.banded.solve(young,self.force)
            self.solves+=1
            self.rhs+=u.shape[1]
            return u
        vals=np.bincount(m.scatter,weights=m.coeff*young[m.element])
        K=sparse.csc_matrix((vals,m.indices,m.indptr),shape=(len(m.free),)*2)
        lu=splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
        u=np.zeros_like(self.force)
        u[m.free]=lu.solve(self.force[m.free])
        self.solves+=1
        self.rhs+=u.shape[1]
        return u

    def response(self,index,rho,base,u):
        m=self.sys.mesh
        mat=self.maps[index] if index>=0 else 1.
        young=base*mat
        strain=np.einsum('eil,ik->ekl',u[m.dofs],self.sys.strain,optimize=True)
        en=np.einsum('ekl,ekl->e',strain,strain)
        work=(self.force*u).sum(axis=0)
        return State(index,float(work.sum()),-3*(1-EMIN)*(m.HT@(rho**2*mat*en)),
                     strain,young[:,None,None]*strain,work)


    def direct(self,x,index):
        rho,base=self.modulus(x)
        u=self.displacement(base*self.maps[index] if index>=0 else base)
        return self.response(index,rho,base,u)


def efficient_full(cat,x,k):
    """Keep only current winners and differentiate only the final winners."""
    import heapq
    rho,base=cat.modulus(x)
    heap=[]
    values=np.zeros(len(cat.maps))
    for i,mat in enumerate(cat.maps):
        u=cat.displacement(base*mat)
        values[i]=np.sum(cat.force*u)
        item=(values[i],-i,u)
        if len(heap)<k:
            heapq.heappush(heap,item)
        elif item[:2]>heap[0][:2]:
            heapq.heapreplace(heap,item)
    active=[cat.response(-i,rho,base,u) for val,i,u in sorted(heap,reverse=True)]
    return active,values


def top(states,k):
    return sorted(states,key=lambda s:(-s.value,s.index))[:k]


def exhaustive(cat,x,k):
    states=[cat.direct(x,i) for i in range(len(cat.maps))]
    active=top(states,k)
    return np.mean([s.value for s in active]),np.mean([s.grad for s in active],axis=0),active,states
