"""Exact-tail oracle using one scalar energy vector per observation."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky_banded,LinAlgError


def coercivity(cat):
    """Lower bound for the unit-material free matrix from a shifted banded Cholesky."""
    m=cat.sys.mesh
    n=len(m.free)
    # The discrete energy is defined with the five nonrigid element modes.
    coeff=(cat.sys.strain@cat.sys.strain.T).ravel()[m.slots%64]
    vals=np.bincount(m.scatter,weights=coeff)
    A=sparse.csc_matrix((vals,m.indices,m.indptr),shape=(n,n))
    low=sparse.tril(A,format='coo')
    band=int(max(low.row-low.col))
    ab=np.zeros((band+1,n))
    ab[low.row-low.col,low.col]=low.data
    shift=.01/(cat.sys.ny+1)**2
    for _ in range(24):
        trial=ab.copy()
        trial[0]-=shift
        try:
            chol=cholesky_banded(trial,lower=True,check_finite=False)
            break
        except LinAlgError:
            shift/=2
    else:
        raise ArithmeticError('no coercivity witness')
    L=sparse.diags([row[:n-i] for i,row in enumerate(chol)],-np.arange(band+1),format='csr')
    err=A-shift*sparse.eye(n)-L@L.T
    mag=abs(L)@abs(L).T
    gamma=32*(band+2)*np.finfo(float).eps
    eta=float(np.max(abs(err).sum(axis=1)))+gamma*float(np.max(mag.sum(axis=1)))+1e-13
    if shift<=eta:
        raise ArithmeticError('inconclusive coercivity factorization')
    return shift-eta


@dataclass
class Observation:
    state: object
    density: np.ndarray
    residual_norm: float
    lower: float
    source_modulus: np.ndarray


def observe(cat,x,i):
    s=cat.direct(x,i)
    rho,base=cat.modulus(x)
    young=base*cat.maps[i] if i>=0 else base
    density=np.einsum('ekl,ekl->e',s.flux,s.flux)
    local=np.einsum('ekl,ak->eal',s.flux,cat.sys.strain,optimize=True)
    dofs=cat.sys.mesh.dofs.ravel()
    r=cat.force.copy()
    for col in range(r.shape[1]):
        r[:,col]-=np.bincount(dofs,weights=local[:,:,col].ravel(),minlength=r.shape[0])
    scale=np.linalg.norm(local)+np.linalg.norm(cat.force)
    resid=np.linalg.norm(r[cat.sys.mesh.free])+128*np.finfo(float).eps*scale
    primal=2*s.value-float(np.einsum('ekl,ekl,e->',s.strain,s.strain,young))
    margin=1e-11*(1+abs(primal)+abs(s.value))
    return Observation(s,density,resid,primal-margin,young)


@dataclass
class Witness:
    density: np.ndarray
    residual_norm: float


def bounds(w,inv,scale):
    raw=np.maximum(inv@w.density,0.)
    return (np.sqrt(raw)*(1+1e-11)+w.residual_norm*scale)**2+1e-12


def tail(cat,x,k,memory=(),variant='transport',capacity=6,return_witnesses=False):
    """Return exact active solves, or flag numerically indistinguishable membership."""
    start=perf_counter()
    if not hasattr(cat,'lam'):
        cat.lam=coercivity(cat)
    _,base=cat.modulus(x)
    inv=(1/cat.maps)/base
    scale=np.sqrt(np.max(inv,axis=1)/cat.lam)
    used=0
    stored=list(memory[-capacity:]) if variant!='static' else []
    if not stored:
        stored=[observe(cat,x,-1)]
        used+=1
    hi=np.full(len(inv),np.inf)
    for w in stored:
        hi=np.minimum(hi,bounds(w,inv,scale))
    if variant in ('static','history'):
        # Independent value queries from a frozen public interval model.
        expand=False
    else:
        expand=True
    exact={}
    pending=np.ones(len(inv),dtype=bool)
    threshold=-np.inf
    while np.any(pending):
        index=int(np.argmax(np.where(pending,hi,-np.inf)))
        if hi[index]<threshold:
            break
        w=observe(cat,x,index)
        used+=1
        exact[index]=w
        pending[index]=False
        if expand:
            hi=np.minimum(hi,bounds(w,inv,scale))
        else:
            hi[index]=min(hi[index],bounds(w,inv[index:index+1],scale[index:index+1])[0])
        if len(exact)>=k:
            threshold=np.partition([v.lower for v in exact.values()],-k)[-k]
    active=sorted(exact.values(),key=lambda v:(-v.state.value,v.state.index))[:k]
    remaining=np.ones(len(inv),dtype=bool)
    remaining[[w.state.index for w in active]]=False
    cutoff=min(w.lower for w in active)
    excluded=float(max(hi[remaining])) if remaining.any() else 0.
    new_memory=[Witness(w.density,w.residual_norm) for w in (stored+list(exact.values()))[-capacity:]]
    status=dict(used=used,evaluated=list(exact),seconds=perf_counter()-start,
                ambiguous=bool(remaining.any() and excluded>=cutoff),cutoff=cutoff,excluded_upper=excluded,
                upper_risk=float(np.partition(hi,-k)[-k:].mean()),max_residual=max(w.residual_norm for w in active))
    if return_witnesses:
        status['witnesses']=stored+list(exact.values())
    return np.mean([w.state.value for w in active]),np.mean([w.state.grad for w in active],axis=0),active,new_memory,status
