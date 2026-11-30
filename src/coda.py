"""Reduced linear CoDA adaptation with a rank-one actuator-weight hypernetwork.
Fits shared weights and one scalar per 12-transition training support; no gain labels.
Online support starts with an uncertain state estimated at the start of that window.
"""
import numpy as np
from evaluate import POD
from world import N,STEPS

def fit(system):
    pod=POD(system,1)
    with np.load(f'data/{system}_train.npz') as z:
        x=z['x'].reshape(len(z['ids']),STEPS+1,-1)
        a=z['a'].reshape(-1,12)
    h=(x-pod.center)@pod.B
    d=h.shape[-1]
    now=h[:,:-1].reshape(-1,12,d)
    target=h[:,1:].reshape(-1,12,d)
    X=np.concatenate((now,a[...,None],np.ones_like(a[...,None])),2)
    xx=X.reshape(-1,d+2)
    codes=np.zeros(len(a))
    direction=np.zeros(d)
    curve=[]
    for _ in range(12):
        shared=np.linalg.lstsq(xx,(target-codes[:,None,None]*a[...,None]*direction).reshape(-1,d),rcond=None)[0]
        residual=target-X@shared
        change=(a[...,None]*residual).sum(1)/(a*a).sum(1)[:,None]
        direction=np.linalg.eigh(change.T@change)[1][:,-1]
        if direction[np.argmax(abs(direction))]<0:direction=-direction
        codes=(change@direction)/(1+.01/(a*a).sum(1))
        codes-=codes.mean()
        curve.append(float(np.mean((residual-codes[:,None,None]*a[...,None]*direction)**2)))
    np.savez(f'results/{system}_coda.npz',basis=pod.B,center=pod.center,A=shared,vec=direction*codes.std(),
             initial=np.mean(h[:,0],0),cov=np.cov(h[:,0].T),curve=curve)

class SupportFit:
    def __init__(self,system,batch,window=12,adapt=True,profile=True):
        z=np.load(f'results/{system}_coda.npz')
        self.B=z['basis'];self.A=z['A'];self.center=z['center'];self.vec=z['vec']
        self.h=np.tile(z['initial'],(batch,1))
        self.initial_cov=z['cov']
        self.c=np.zeros(batch)
        self.y=[];self.m=[];self.actions=[];self.priors=[]
        self.window=window;self.adapt=adapt;self.profile=profile
        self.bounds=(self.initial_cov.diagonal()+.0025).clip(.005)
    def update(self,y,m,prev):
        n,d=self.h.shape
        prior=self.h if prev is None else self.step(self.h,self.c,prev)
        self.priors.append(prior.copy())
        self.y.append(y)
        self.m.append(m)
        if prev is not None:self.actions.append(prev)
        w=min(self.window,len(self.y))
        S=np.eye(d)
        z0=self.priors[-w]
        zbase=z0.copy()
        direction=np.zeros_like(zbase)
        normal=np.tile(np.diag(np.r_[1/self.bounds,1.])[None],(n,1,1))
        score=np.zeros((n,d+1))
        if not self.profile:normal[:,range(d),range(d)]+=1e5
        for k in range(w):
            ix=np.where(self.m[k-w])[1].reshape(n,-1)
            H=self.B[ix]
            linear=np.concatenate((H@S,(H@direction[...,None])),axis=-1)
            r=np.take_along_axis(self.y[k-w],ix,axis=1)-self.center[ix]-(H@zbase[...,None])[...,0]
            # Includes POD truncation and accumulated transition error.
            variance=.035**2*(1+.2*k)
            normal+=linear.transpose(0,2,1)@linear/variance
            score+=(linear.transpose(0,2,1)@r[...,None])[...,0]/variance
            if k+1<w:
                a=self.actions[k-w+1]
                zbase=self.step(zbase,np.zeros(n),a)
                direction=direction@self.A[:-2]+a[:,None]*self.vec
                S=self.A[:-2].T@S
        if not self.adapt:normal[:,-1,-1]+=1e10
        sol=np.linalg.solve(normal,score[...,None])[...,0]
        self.c=sol[:,-1].clip(-3,3)
        self.h=zbase+sol[:,:d]@S.T+self.c[:,None]*direction
    def step(self,h,c,a):
        return h@self.A[:-2]+a[:,None]*(self.A[-2]+c[:,None]*self.vec)+self.A[-1]
    def forecast(self,plan):
        h=self.h.copy()
        out=[]
        for a in plan.T:
            h=self.step(h,self.c,a)
            out.append((h@self.B.T+self.center).reshape(len(h),-1,N))
        return out

if __name__=='__main__':
    for system in ('burgers','reaction'):fit(system)
