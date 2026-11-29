"""Observability and library identification from state observations of a periodic PDE."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

cfg=json.loads(Path('config.json').read_text())
truth=np.array(cfg['true_coefficients'])
n=cfg['n_x']
x=2*np.pi*np.arange(n)/n
t=np.arange(cfg['nt'])*cfg['dt']
k=np.fft.rfftfreq(n,1/n)
dx=2*np.pi/n
lam=truth[0]+1j*k*truth[1]-k**2*truth[2]

def trajectories(rng,count,modes,force=0):
    weights=rng.normal(size=(count,len(modes),2))/np.sqrt(len(modes))
    arg=np.array(modes)[:,None]*x
    u0=weights[:,:,0]@np.cos(arg)+weights[:,:,1]@np.sin(arg)
    init=np.fft.rfft(u0)[:,None,:]
    phase=np.exp(t[:,None]*lam)
    gain=np.broadcast_to(t[:,None],phase.shape).astype(complex).copy()
    gain[:,1:]=np.expm1(t[:,None]*lam[1:])/lam[1:]
    f=np.fft.rfft(force*np.cos(3*x))
    return np.fft.irfft(init*phase+gain*f,n=n,axis=-1)

def point(u,oracle=False):
    v=u[:,1:-1]
    if oracle:
        sp=np.fft.rfft(v)
        ux=np.fft.irfft(1j*k*sp)
        uxx=np.fft.irfft(-k**2*sp)
        y=np.fft.irfft(lam*sp)
        nonlinear=np.fft.irfft(1j*k*np.fft.rfft(v*v/2))
    else:
        ux=(np.roll(v,-1,axis=-1)-np.roll(v,1,axis=-1))/(2*dx)
        uxx=(np.roll(v,-1,axis=-1)+np.roll(v,1,axis=-1)-2*v)/dx**2
        y=(u[:,2:]-u[:,:-2])/(2*cfg['dt'])
        nonlinear=(np.roll(v*v,-1,axis=-1)-np.roll(v*v,1,axis=-1))/(4*dx)
    return np.stack([v,ux,uxx,nonlinear],axis=-1).reshape(-1,4),y.ravel()

def weak(u):
    # Integration by parts against Fourier modes and compact temporal test functions.
    modes=np.arange(1,7)
    s=np.fft.rfft(u,axis=-1)[:,:,modes]/n
    sq=np.fft.rfft(u*u/2,axis=-1)[:,:,modes]/n
    feats=np.stack([s,1j*modes*s,-modes**2*s,1j*modes*sq],axis=-1)
    A=[]; b=[]
    for j in range(0,len(t)-20,5):
        sl=slice(j,j+21)
        tau=(t[sl]-t[j])/(20*cfg['dt'])
        h=np.sin(np.pi*tau)**2
        hp=np.pi*np.sin(2*np.pi*tau)/(20*cfg['dt'])
        a=trapezoid(feats[:,sl]*h[None,:,None,None],t[sl],axis=1).reshape(-1,4)
        y=-trapezoid(s[:,sl]*hp[None,:,None],t[sl],axis=1).ravel()
        A.extend([a.real,a.imag]); b.extend([y.real,y.imag])
    return np.concatenate(A),np.concatenate(b)

def fit(A,y,known):
    # Use sufficient statistics so that all 15 supports cost one pass over the states.
    gram=A.T@A
    rhs=A.T@y
    yy=y@y
    best=np.inf
    for width in range(1,5):
        for idx in itertools.combinations(range(4),width):
            if known and idx!=(1,2):continue
            g=gram[np.ix_(idx,idx)]
            if np.linalg.matrix_rank(g,tol=np.max(abs(g))*1e-10)<width:continue
            v=np.linalg.solve(g,rhs[list(idx)])
            rss=max(yy-2*v@rhs[list(idx)]+v@g@v,yy*1e-10)
            bic=len(y)*np.log(rss/len(y))+width*np.log(len(y))
            if bic<best:
                best=bic
                coeff=np.zeros(4); coeff[list(idx)]=v
    return coeff

def rollout(coeff,initial,force):
    # Independent method of lines, fourth-order centered space and RK4 in time.
    a,b,c,d=coeff
    v=initial.copy()
    f=force*np.cos(3*x)
    def rhs(z):
        m2,m,p,p2=(np.roll(z,i,axis=-1) for i in (2,1,-1,-2))
        first=(m2-8*m+8*p-p2)/(12*dx)
        second=(-m2+16*m-30*z+16*p-p2)/(12*dx**2)
        flux=(m2*m2-8*m*m+8*p*p-p2*p2)/(24*dx)
        return a*z+b*first+c*second+d*flux+f
    if c< -1e-6:return None
    h=.004
    for _ in range(round(t[-1]/h)):
        p=rhs(v); q=rhs(v+h*p/2); r=rhs(v+h*q/2); s=rhs(v+h*r)
        v+=h*(p+2*q+2*r+s)/6
        if not np.isfinite(v).all() or np.max(abs(v))>100:return None
    return v

def main():
    rows=[]
    cache={}
    for rep in range(cfg['repeats']):
        train_seed=cfg['seed']+rep
        test_seed=cfg['seed']+10000+rep
        tests=[trajectories(np.random.default_rng(test_seed),cfg['n_test_ic'],cfg['test_modes'],f) for f in (0,.3)]
        def test_error(coeff,i):
            key=(rep,tuple(np.round(coeff,10)),i)
            if key not in cache:
                ref=tests[i]
                pred=rollout(coeff,ref[:,0],(0,.3)[i])
                cache[key]=None if pred is None else np.mean(np.linalg.norm(pred-ref[:,-1],axis=1)/np.linalg.norm(ref[:,-1],axis=1))
            return cache[key]
        for family,modes in cfg['train_modes'].items():
            clean=trajectories(np.random.default_rng(train_seed),cfg['n_train_ic'],modes)
            rank=np.linalg.matrix_rank(point(clean,True)[0],tol=1e-7)
            noise=np.random.default_rng(train_seed+1000).normal(size=clean.shape)
            for sigma in cfg['noise_fractions']:
                obs=clean+sigma*np.sqrt(np.mean(clean**2))*noise
                designs={'A_known_weak':weak(obs),'C_weak':weak(obs),'C_point':point(obs)}
                if sigma==0:designs['B_oracle']=point(clean,True)
                for method,(A,y) in designs.items():
                    coeff=fit(A,y,method=='A_known_weak')
                    row=dict(rep=rep,train_seed=train_seed,test_seed=test_seed,excitation=family,noise=sigma,method=method,clean_rank=rank,support_ok=int(np.array_equal(coeff!=0,truth!=0)),coefficient_l2=float(np.linalg.norm(coeff-truth)),free_error=test_error(coeff,0),forced_error=test_error(coeff,1))
                    row.update(zip(cfg['candidate_terms'],coeff)); rows.append(row)
    with open('rows.csv','w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    summary=[]
    for group,g in itertools.groupby(sorted(rows,key=lambda r:(r['excitation'],r['noise'],r['method'])),key=lambda r:(r['excitation'],r['noise'],r['method'])):
        vals=list(g)
        summary.append(dict(group=group,rank=int(vals[0]["clean_rank"]),support=sum(r['support_ok'] for r in vals),total=len(vals),invalid=sum(r['free_error'] is None for r in vals),**{m:float(np.median(v)) if (v:=[r[m] for r in vals if r[m] is not None]) else None for m in ('coefficient_l2','free_error','forced_error')}))
    Path('result.json').write_text(json.dumps(summary,indent=2)+'\n')
    for r in summary: print(r)
if __name__=='__main__':main()
