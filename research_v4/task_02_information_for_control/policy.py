"""Policies see public candidate models, a known initial mean, target and observations.

For these periodic systems the mean is a sufficient output for this objective.
All design simulations below are disposable forecasts, never plant queries.
"""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import logsumexp

cfg=json.loads(Path(__file__).with_name('protocol.json').read_text())
DT=cfg['time_step']
PENALTY=DT*cfg['energy_weight']
SIGMA=cfg['sigma']
NODES=np.linspace(*cfg['theta_range'],cfg['nodes'])
RATES=np.r_[0.,NODES]
PRIOR=np.r_[.5,np.full(len(NODES),.5/len(NODES))]
INNOVATIONS=np.array([-np.sqrt(3.),0.,np.sqrt(3.)])
QUAD=np.array([1/6,2/3,1/6])

@njit(cache=True)
def transition(rate,gain):
    decay=np.exp(-rate*DT)
    factor=gain*(-np.expm1(-rate*DT)/rate if rate!=0 else DT)
    return decay,factor

@njit(cache=True)
def system(x,rate,gain,target,weights):
    h=len(target)
    decay,factor=transition(rate,gain)
    effects=np.zeros((h,h)); base=np.zeros(h)
    for i in range(h):
        x*=decay; base[i]=x-target[i]
        for j in range(i+1):
            effects[i,j]=factor*decay**(i-j)
    Q=effects.T@(weights.reshape(h,1)*effects)+PENALTY*np.eye(h)
    lin=effects.T@(weights*base)
    return Q,lin,(base**2)@weights

@njit(cache=True)
def plan(x,rate,gain,target,weights):
    q,b,_=system(x,rate,gain,target,weights)
    # Exact unconstrained warm start; projected coordinate descent only on box hits.
    raw=np.linalg.solve(q,-b)
    if np.max(np.abs(raw))<=1:
        return raw
    a=np.clip(raw,-1.,1.)
    for _ in range(300):
        change=0.
        for j in range(len(a)):
            val=min(1.,max(-1.,a[j]-(b[j]+q[j]@a)/q[j,j]))
            change=max(change,abs(val-a[j]));a[j]=val
        if change<1e-10:break
    return a

@njit(cache=True)
def follow(x,rate,gain,actions,target,weights):
    decay,factor=transition(rate,gain)
    loss=0.
    for i,a in enumerate(actions):
        x=decay*x+factor*a
        loss+=weights[i]*(x-target[i])**2+PENALTY*a*a
    return loss

def robust_action(states,targets,weights):
    # Convex epigraph of the worst open-loop particle cost, solved with gradients.
    Q,b,const=map(np.array,zip(*(system(x,r,1.,targets,weights) for x,r in zip(states,RATES))))
    def costs(a):return np.einsum('j,mjk,k->m',a,Q,a)+2*b@a+const
    h=len(targets)
    cons=dict(type='ineq',fun=lambda z:z[-1]-costs(z[:h]),
              jac=lambda z:np.column_stack((-2*((Q@z[:h])+b),np.ones(len(Q)))))
    grad=np.r_[np.zeros(h),1.]
    sol=minimize(lambda z:z[-1],np.r_[np.zeros(h),const.max()],jac=lambda z:grad,
                 constraints=cons,method='SLSQP',bounds=[(-1,1)]*h+[(None,None)],
                 options=dict(ftol=1e-10,maxiter=100))
    return sol.x[0],bool(sol.success)

def update(logw, predictions, observed):
    residual=(predictions-observed)/SIGMA
    new=logw-.5*residual**2
    return new-logsumexp(new),residual**2

def action(method,states,logw,target,weights,first,oracle_model=None):
    p=np.exp(logw)
    if method=='oracle':
        state,rate,gain=oracle_model
        return plan(state,rate,gain,target,weights)[0],False,'known model CE',[],True
    if method=='robust':
        a,ok=robust_action(states,target,weights)
        return a,False,'minimize worst library cost',[],ok
    base=plan(p@states,p@RATES,1.,target,weights)[0]
    if not first or method=='passive':
        return base,False,'posterior mean CE',[],True
    if method=='fixed':
        a=np.copysign(cfg['fixed_amplitude'],target[-1])
        return a,True,'preset DC in target direction',[],True
    choices=np.unique(np.r_[base,cfg['probe_candidates']])
    # No probe is first, making it the deterministic tie breaker.
    choices=np.r_[base,choices[abs(choices-base)>1e-12]]
    decay=np.exp(-RATES*DT)
    gains=np.array([transition(r,1.)[1] for r in RATES])
    scores=[]
    for a in choices:
        next_state=decay*states+gains*a
        if method=='info':
            # Discrete model mutual information via Gaussian quadrature.
            info=0.
            for i,mu in enumerate(next_state):
                for eps,w in zip(INNOVATIONS,QUAD):
                    post,_=update(logw,next_state,mu+SIGMA*eps)
                    true_group=0 if i==0 else 1
                    mass=(np.exp(post[0]),np.exp(post[1:]).sum())[true_group]
                    prior=(p[0],p[1:].sum())[true_group]
                    info+=p[i]*w*np.log(max(mass,1e-300)/prior)
            score=-info
        else:
            score=weights[0]*(p@((next_state-target[0])**2))+PENALTY*a*a
            for i,mu in enumerate(next_state):
                if method=='hedge':
                    # Same action search and CE plan, posterior frozen for scoring.
                    future=plan(p@next_state,p@RATES,1.,target[1:],weights[1:])
                    score+=p[i]*follow(mu,RATES[i],1.,future,target[1:],weights[1:])
                    continue
                for eps,w in zip(INNOVATIONS,QUAD):
                    post=np.exp(update(logw,next_state,mu+SIGMA*eps)[0])
                    future=plan(post@next_state,post@RATES,1.,target[1:],weights[1:])
                    score+=p[i]*w*follow(mu,RATES[i],1.,future,target[1:],weights[1:])
        scores.append(score)
    k=int(np.argmin(scores))
    return choices[k],k!=0,method+' minimum score incl. CE option',list(zip(choices,scores)),True

