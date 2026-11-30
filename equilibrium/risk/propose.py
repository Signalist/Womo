from time import perf_counter
import numpy as np
from material import Catalogue
from majorize import MajorPolicy
from policies import Policy
from loop import connection
from physical import oc

def maps(cat,family,amplitude):
    if family!='localized':
        return cat.maps
    rng=np.random.default_rng(cat.seed+1200000)
    y,x=np.indices((cat.sys.ny,2*cat.sys.ny),dtype=float)
    xy=np.stack([(x.ravel()+.5)/cat.sys.ny,(y.ravel()+.5)/cat.sys.ny],axis=-1)
    centers=rng.uniform([0.,0.],[2.,1.],size=(len(cat.maps),3,2))
    width=rng.uniform(.11,.33,size=(len(cat.maps),3))
    weight=rng.uniform(-1.1,.8,size=(len(cat.maps),3))
    distance=((xy[None,None,:,:]-centers[:,:,None,:])**2).sum(axis=3)
    return np.exp(amplitude*(weight[:,:,None]*np.exp(-distance/(2*width[:,:,None]**2))).sum(axis=1))


def problem(ny,seed,family,count=48):
    worst=family.endswith('worst')
    family=family.removesuffix('-worst')
    support=.75 if family=='clamp' else 1.
    k=1 if worst else 3
    amp=1.2 if family=='localized' else .85
    c=Catalogue(ny,seed,count,amplitude=amp,rank=2 if family=='load' else 1,support=support)
    c.maps=maps(c,family,amp)
    c.enable_band()
    return c,support,k


def proposals(seed,family,kind,steps,checkpoints,count=48,ny=12):
    start=perf_counter()
    cat,support,k=problem(ny,seed,family,count)
    if kind=='oc':
        policy=Policy('galerkin',k)
    else:
        policy=MajorPolicy(kind,k)
    x=np.full(cat.n,cat.sys.volume)
    out=[]
    for step in range(1,steps+1):
        if kind=='oc':
            j,g,ids,amb=policy.run(cat,x)
            nx=oc(cat.sys.mesh,x,g,move=.1)
        else:
            j,ids,amb,nx,_=policy.run(cat,x)
        if step in checkpoints:
            rho=cat.modulus(x)[0]
            order=np.r_[ids,np.setdiff1d(np.arange(count),ids)]
            out.append(dict(step=step,rho=rho.copy(),order=order,online=perf_counter()-start,
                            coarse=cat.solves,connected=connection(rho,ny,support),
                            volume=float(rho.mean()),pred=j))
        x=nx
    return out
