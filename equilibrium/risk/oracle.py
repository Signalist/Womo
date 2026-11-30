"""Exact finite-tail evaluation via transported equilibrated energy witnesses."""
from time import perf_counter
import numpy as np
from material import top


def energies(a):
    return np.einsum('iej,iej->i',a,a) if a.ndim==3 else (a*a).sum(axis=1)


def cuts(states,young,inv):
    stress=np.stack([energies(s.flux) for s in states])
    strain=np.stack([energies(s.strain) for s in states])
    work=np.array([s.value for s in states])
    upper=np.min(stress@inv.T,axis=0)
    lower=np.max(work[:,None]**2/np.maximum(strain@young.T,1e-30),axis=0)
    return lower,upper


def mixed(states,young,inv):
    # Use one scalar coefficient for all load columns. A weighted sum of
    # same-load statically admissible solutions stays statically admissible.
    m=len(states)
    qs=np.array([s.flux.reshape(len(s.flux),-1) for s in states])
    es=np.array([s.strain.reshape(len(s.strain),-1) for s in states])
    w=np.array([s.value for s in states])
    def gram(v,weights):
        local=np.einsum('aek,bek->abe',v,v,optimize=True)
        return (weights@local.reshape(m*m,-1).T).reshape(-1,m,m)
    A=gram(es,young)
    D=gram(qs,inv)
    # Regularize using actual energy tests of the resulting fields, ensuring
    # upper / lower signs even when snapshots are nearly dependent.
    eye=np.eye(m)
    def stabilize(G):
        return G+(1e-10*np.trace(G,axis1=1,axis2=2)/m+1e-16)[:,None,None]*eye
    a=np.linalg.solve(stabilize(A),np.broadcast_to(w,(len(A),m))[...,None])[...,0]
    lo=2*(a@w)-np.einsum('si,sij,sj->s',a,A,a)
    b=np.linalg.solve(stabilize(D),np.ones((len(D),m,1)))[...,0]
    b/=b.sum(axis=1,keepdims=True)
    hi=np.einsum('si,sij,sj->s',b,D,b)
    return lo,hi


def evaluate(cat,x,k,kind='mixed',cache=(),limit=5):
    _,base=cat.modulus(x)
    young=cat.maps*base
    inv=1/young
    n=len(young)
    exact={}
    history=list(cache)
    snapshots=history[-limit:]
    if not snapshots:
        snapshots=[cat.direct(x,-1)]
    hi=np.full(n,np.inf)
    lo=np.zeros(n)
    elapsed_bounds=0.
    while True:
        tick=perf_counter()
        if kind=='mixed' and len(snapshots)>1:
            low,bound=mixed(snapshots,young,inv)
        else:
            low,bound=cuts(snapshots,young,inv)
        # Numerical buffer is deliberately biased toward requesting extra FEMs.
        hi=np.minimum(hi,bound*(1+1e-8)+1e-10)
        lo=np.maximum(lo,low*(1-1e-8)-1e-10)
        if np.any(lo>hi+1e-6*np.maximum(hi,1)):
            raise ArithmeticError('inconsistent scenario energy interval')
        # Exclude a scenario only when its upper bound is below kth certified
        # lower bound. Exact active states still needed for an exact gradient.
        cutoff=np.partition(lo,-k)[-k]
        possible=hi>=cutoff
        if exact:
            possible[list(exact)]=False
        elapsed_bounds+=perf_counter()-tick
        if not possible.any():
            break
        i=int(np.argmax(np.where(possible,hi,-np.inf)))
        s=cat.direct(x,i)
        exact[i]=s
        hi[i]=lo[i]=s.value
        if kind!='nominal':
            snapshots=(snapshots+[s])[-limit:]
    active=top(exact.values(),k)
    assert len(active)==k
    return np.mean([s.value for s in active]),np.mean([s.grad for s in active],axis=0),active,dict(
        evaluated=list(exact),lower=lo.tolist(),upper=hi.tolist(),bounds_s=elapsed_bounds)


