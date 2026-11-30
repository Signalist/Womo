"""A separate, blind two-parameter observer for an endogenous hidden reaction change."""
import numpy as np
import pandas as pd
from world import *
from observer import Physics
from pathlib import Path

def true_step(x,a,g,beta):
    h=DT/12
    def f(z):
        dx=rhs(z,a,g,'reaction')
        dx[:,1]+=(beta[:,None]-.52)*z[:,0]
        return dx
    for _ in range(12):x=x+h*f(x+.5*h*f(x))
    return x

def step(p,z,a,tangent):
    # Column order u, v, effective forced gain, hidden reaction coefficient.
    def field(z):
        x=z[:,:-1]
        f=p.drift(x,a)
        f[:,N:2*N]+=(z[:,-1:]-p.v[1])*x[:,:N]
        return np.column_stack((f,np.zeros(len(f))))
    def jac(z):
        old=p.jac(z[:,:-1],a)
        j=np.zeros((len(z),2*N+2,2*N+2))
        j[:,:-1,:-1]=old
        ii=np.arange(N)
        j[:,N+ii,ii]=z[:,-1:]
        j[:,N+ii,-1]=z[:,:N]
        return j
    mid=z+.5*DT*field(z)
    out=z+DT*field(mid)
    if not tangent:return out
    I=np.eye(out.shape[1])
    return out,I+DT*jac(mid)@(I+.5*DT*jac(z))

def run():
    ids=np.arange(89000,89128)
    x,a,g,mask,eps,j,back=map(np.stack,zip(*[parameters(int(i),'reaction',128,'fixed') for i in ids]))
    p=Physics('reaction')
    rng=np.random.default_rng(74619)
    b0=rng.uniform(.35,.7,len(x));b1=rng.uniform(.22,.85,len(x))
    beta=np.where(np.arange(STEPS)[None,:]>=j[:,None],b1[:,None],b0[:,None])
    beta[ids%4==0]=b0[ids%4==0,None]
    init=np.tile(np.r_[p.init,p.prior,p.v[1]],(len(x),1))
    D=init.shape[1];P=np.zeros((len(x),D,D))
    P[:,:-2,:-2]=p.P+np.eye(2*N)*.0005
    P[:,-2,-2]=.43**2;P[:,-1,-1]=.16**2
    estim=[(init.copy(),P.copy()) for _ in range(4)]
    indices=np.arange(len(x))[:,None]
    rows=[]
    for t in range(STEPS):
        for k,(z,cov) in enumerate(estim):
            v=k%2
            learn_beta=k<2
            if t:
                z,J=step(p,z,a[:,t-1],True)
                cov=J@cov@J.transpose(0,2,1)+np.diag([.004**2]*(2*N)+[.055**2,.025**2])
            m=mask[:,v,t]
            ix=np.where(m)[1].reshape(len(x),-1)
            ph=cov[indices,ix,:].transpose(0,2,1)
            s=cov[indices[:,:,None],ix[:,:,None],ix[:,None,:]]+SIGMA**2*np.eye(4)
            K=np.linalg.solve(s,ph.transpose(0,2,1)).transpose(0,2,1)
            if not learn_beta:K[:,-1]=0
            y=x[:,0,::4]+eps[:,t]
            z+=(K@(y[indices,ix]-z[indices,ix])[...,None])[...,0]
            c=K@ph.transpose(0,2,1)
            cov+=K@s@K.transpose(0,2,1)-c-c.transpose(0,2,1)
            z[:,-1]=z[:,-1].clip(.05,1.2)
            z[:,-2]=z[:,-2].clip(-.5,2.8)
            estim[k]=(z,cov)
            for i,id in enumerate(ids):
                if t in (15,35,55):rows.append(dict(id=id,t=t,layout=('locked','crossed')[v],adaptive_beta=learn_beta,
                    true_beta=beta[i,t],beta=z[i,-1],forced_mae=abs(z[i,-2]-(g[i,t]+.07)),beta_mae=abs(z[i,-1]-beta[i,t])))
        x=true_step(x,a[:,t],g[:,t],beta[:,t])
    return pd.DataFrame(rows)
if __name__=='__main__':run().to_csv('results/reaction_shift.csv',index=False)
