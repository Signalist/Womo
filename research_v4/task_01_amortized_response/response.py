"""Discrete Burgers RK4 and its tangent; leading row is the nominal trajectory.

The remaining rows carry independent directional derivatives. With one direction
this is a matrix-free JVP, with no directions it is a forward solve.
"""
import numpy as np
from numba import njit
from scipy.signal import resample
from common import basis, dt, prior

@njit(cache=True)
def jet_rhs(uv, force, out):
    nd, n = uv.shape
    inv = n / (2*np.pi)
    for i in range(n):
        a, b, c, d = (i-2)%n, (i-1)%n, (i+1)%n, (i+2)%n
        for j in range(nd):
            lap = (-uv[j,a]+16*uv[j,b]-30*uv[j,i]+16*uv[j,c]-uv[j,d])*inv**2/12
            flux = (uv[0,a]*uv[j,a]-8*uv[0,b]*uv[j,b]+8*uv[0,c]*uv[j,c]-uv[0,d]*uv[j,d])*inv/12
            out[j,i] = .06*lap - flux*(.5 if j==0 else 1.) + force[j,i]

@njit(cache=True)
def jet(u, actions, directions, modes, interval, substeps):
    count, h, _ = directions.shape
    v = np.zeros((1+count,len(u)))
    v[0] = u
    result = np.empty((1+count,h,len(u)))
    k1, k2, k3, k4 = (np.empty_like(v),np.empty_like(v),np.empty_like(v),np.empty_like(v))
    delta = interval/substeps
    for s in range(h):
        force = np.empty_like(v)
        force[0] = actions[s] @ modes
        for j in range(count):
            force[j+1] = directions[j,s] @ modes
        for _ in range(substeps):
            jet_rhs(v,force,k1)
            jet_rhs(v+.5*delta*k1,force,k2)
            jet_rhs(v+.5*delta*k2,force,k3)
            jet_rhs(v+delta*k3,force,k4)
            v += (delta/6)*(k1+2*k2+2*k3+k4)
        result[:,s,:] = v
    return result

def tangent(u, a, hold, coarse=False, directions=None):
    h = len(a)
    if directions is None:
        directions = np.eye(a.size).reshape(-1,h,2)
    if coarse:
        small = jet(resample(u,16),a,directions,basis[:,::4].copy(),dt*hold,4*hold)
        return resample(small,64,axis=-1)
    return jet(u,a,directions,basis,dt*hold,16*hold)

def linearization(u,h,hold):
    # Same constant-mean propagator used by v3/classical. Causal impulse response
    # is shared with the proposal, so its GN reuse requires no extra rollout.
    center = u.mean()
    y = np.empty((h,64))
    jac = np.zeros((2*h,h,64))
    state = u[None,:]
    response = prior(np.zeros((2,64)),np.eye(2),'burgers',dt*hold,center)
    for s in range(h):
        state = prior(state,np.zeros((1,2)),'burgers',dt*hold,center)
        y[s] = state[0]
        for j in range(h-s):
            jac[2*j:2*j+2,j+s,:] = response
        response = prior(response,np.zeros((2,2)),'burgers',dt*hold,center)
    return y, jac

