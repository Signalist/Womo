"""A design model in a statically admissible affine space built from optimization histories."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from elasticity import oc
from synthesis import allocate,density_interp,neighbours
from physical import task


def histories(system,seeds,steps=55,marks=(4,16,55)):
    xs,qs,us,zs=[],[],[],[]
    uniform=np.full(system.n,system.volume)
    _,_,lifting,disp=system.solve(uniform,np.eye(system.ports.shape[1]))
    for seed in seeds:
        Z=task(seed,1)
        x=uniform
        q0=lifting@Z[:,0]
        u0=disp@Z[:,0]
        qlog,ulog=[],[]
        for it in range(1,steps+1):
            _,g,q,u=system.solve(x,Z)
            if it in marks:
                qlog.append(q[:,:,0]-q0)
                ulog.append(u[:,0]-u0)
            if it!=steps:
                x=oc(system.mesh,x,g)
        xs.append(x)
        qs.append(qlog)
        us.append(ulog)
        zs.append(Z[:,0])
    return dict(x=np.array(xs),q=np.array(qs),u=np.array(us),z=np.array(zs),lifting=lifting,disp=disp)


@dataclass
class Space:
    particular: np.ndarray
    modes: np.ndarray

    def __post_init__(self):
        k,n,d=self.modes.shape
        self.gram=np.einsum('aek,bek->abe',self.modes,self.modes,optimize=True).reshape(k*k,n)
        self.cross=np.einsum('aek,ekl->ale',self.modes,self.particular,optimize=True).reshape(k*self.particular.shape[-1],n)

    def project(self,rho):
        w=rho**-3
        k=self.modes.shape[0]
        G=(self.gram@w).reshape(k,k)
        rhs=(self.cross@w).reshape(k,-1)
        # Regularization affects tightness, not equilibrium of the returned field.
        G.flat[::k+1]+=1e-12*max(np.trace(G)/k,1e-16)
        coeff=cho_solve(cho_factor(G,check_finite=False),-rhs,check_finite=False)
        q=self.particular+(self.modes.reshape(k,-1).T@coeff).reshape(self.particular.shape)
        e=np.einsum('ekl,ekl->e',q,q)
        return q,e,float(e@w)


def fitted_space(data,Z,count,stages):
    ids=neighbours(data,Z,count)
    q=data['q'][ids][:,stages]
    return Space(data['lifting']@Z,q.reshape(-1,*q.shape[-2:]))


def minimize(system,x,space,inner):
    m=system.mesh
    for it in range(inner):
        rho=m.H@x
        q,e,ub=space.project(rho)
        x=allocate(m,x*np.maximum((m.HT@(e*rho**-4))/m.dv,1e-32)**.25)
    q,e,ub=space.project(m.H@x)
    return x,q,ub


def update_space(space,q,new_modes,keep=7):
    # Each component of q and its particular has identical external forces.
    for i in range(q.shape[-1]):
        new_modes.append(q[:,:,i]-space.particular[:,:,i])
    return Space(space.particular,np.concatenate([space.modes,np.array(new_modes[-keep:])]))


def dual_path(system,data,Z,settings,rounds=10):
    count,stages,inner=settings
    space=fitted_space(data,Z,count,stages)
    x=density_interp(system,data,Z)
    x=.88*x+.12*system.volume
    current=space
    new_modes=[]
    xs,js,upper=[],[],[]
    for it in range(rounds):
        x,_,bound=minimize(system,x,current,inner)
        j,_,q,_=system.solve(x,Z)
        xs.append(x)
        js.append(j)
        upper.append(bound)
        if it+1<rounds:
            current=update_space(space,q,new_modes)
    return np.array(xs),np.array(js),np.array(upper)
