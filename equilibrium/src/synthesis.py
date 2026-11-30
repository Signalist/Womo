"""Reduced equilibrated loads and optimal material response to a fixed load path."""
from time import perf_counter
import numpy as np
from scipy.linalg import null_space
from elasticity import volume_fit
from physical import Elastic,task


def bank(system,seeds,steps):
    xs,qs,us,zs=[],[],[],[]
    for seed in seeds:
        z=task(seed,1)
        x,q,u,j,_=system.path(z,np.full(system.n,system.volume),steps)
        xs.append(x)
        qs.append(q[:,:,0])
        us.append(u[:,0])
        zs.append(z[:,0])
    return dict(x=np.array(xs),q=np.array(qs),u=np.array(us),z=np.array(zs))


def neighbours(data,Z,k):
    # Sign-invariant distance between load covariances with unit trace.
    z=data['z']
    overlap=np.sum((z@Z)**2,axis=1)
    return np.argsort(-overlap,kind='stable')[:k]


def density_interp(system,data,Z,k=6):
    ids=neighbours(data,Z,k)
    overlap=np.sum((data['z'][ids]@Z)**2,axis=1)
    weight=1/np.maximum(1+np.linalg.norm(Z.T@Z)**2-2*overlap,1e-8)
    return volume_fit(system.mesh,(weight/weight.sum())@data['x'][ids])


def allocate(mesh,root):
    # Minimize a separable reciprocal majorant with box and physical-volume bounds.
    target=root.size*mesh.c.volume
    lo=0.
    hi=1.
    while mesh.dv@np.clip(hi*root,.001,1.)<target:
        hi*=2.
    for _ in range(32):
        mid=(lo+hi)/2
        if mesh.dv@np.clip(mid*root,.001,1.)<=target:
            lo=mid
        else:
            hi=mid
    return np.clip(lo*root,.001,1.)


def synthesize(system,data,Z,k=12,steps=12,initial='mean'):
    ids=neighbours(data,Z,k)
    A=data['z'][ids].T
    q=data['q'][ids]
    a0=np.linalg.lstsq(A,Z,rcond=None)[0]
    N=null_space(A)
    q0=np.einsum('ike,ij->kej',q,a0,optimize=True)
    modes=(N.T@q.reshape(k,-1)).reshape(N.shape[1],system.n,-1)
    gram=np.einsum('aek,bek->abe',modes,modes,optimize=True).reshape(len(N.T)**2,system.n)
    cross=np.einsum('aek,ekl->ale',modes,q0,optimize=True).reshape(len(N.T)*Z.shape[1],system.n)
    m=system.mesh
    x=density_interp(system,data,Z) if initial=='mean' else np.full(system.n,system.volume)
    x=.92*x+.08*system.volume
    bounds=[]
    for step in range(steps+1):
        rho=m.H@x
        reciprocal=rho**-3
        G=(gram@reciprocal).reshape(len(N.T),-1)
        rhs=(cross@reciprocal).reshape(len(N.T),-1)
        b=np.linalg.solve(G,-rhs)
        field=q0+(modes.reshape(len(N.T),-1).T@b).reshape(q0.shape)
        energy=(field*field).sum(axis=(1,2))
        bounds.append(float(reciprocal@energy))
        if step<steps:
            x=allocate(m,x*np.maximum((m.HT@(energy*rho**-4))/m.dv,1e-32)**.25)
    return x,field,np.array(bounds)
