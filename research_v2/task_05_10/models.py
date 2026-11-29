"""Equal-width periodic dynamics. A fixed action Jacobian at zero imposes affine response."""
import numpy as np
from control_env import basis,cfg,dt,n,numeric

k=np.fft.rfftfreq(n)*n
smooth=np.exp(-cfg['nu']*dt*k**2)
mask=k<=cfg['cutoff']
g=np.random.default_rng(cfg['feature_seed'])
ws=g.normal(0,.54,(4,cfg['random_features']))
wa=g.normal(0,.65,(2,cfg['random_features']))
bias=g.normal(0,.35,cfg['random_features'])

def linear(u,a):
    rate=-cfg['nu']*k**2-1j*u.mean(-1,keepdims=True)*k
    prop=np.exp(dt*rate)
    integ=np.full_like(prop,dt)
    np.divide(np.expm1(dt*rate),rate,out=integ,where=abs(rate)>1e-12)
    return np.fft.irfft(prop*np.fft.rfft(u)+integ*np.fft.rfft(a@basis),n=n)

def features(u,a,structure):
    s=np.fft.rfft(u)*smooth*mask
    v=np.fft.irfft(s,n=n);vx=np.fft.irfft(s*(1j*k),n=n)
    center=v-v.mean(-1,keepdims=True)
    state=np.stack((v,vx/2,center,center*vx),axis=-1)
    act=(a[:,:,None]*basis[None]).transpose(0,2,1)
    z=state@ws+bias
    perturb=act@wa
    if structure:
        base=np.tanh(z)
        nonlinear=base+(1-base**2)*perturb
    else:
        nonlinear=np.tanh(z+perturb)
    return np.concatenate((np.ones_like(v[...,None]),state,act,nonlinear),axis=-1)

def predict(method,u,a,weights):
    if method=='numerical':return numeric(u,a)
    if method in ('linear','linear_mpc'):return linear(u,a)
    if method=='noaction':a=np.zeros_like(a)
    base=linear(u,a)
    phi=features(u,a,method.startswith('structured'))
    correction=phi@weights[method]
    return base+dt*np.fft.irfft(np.fft.rfft(correction)*mask,n=n)
