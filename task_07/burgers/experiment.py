import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.integrate import simpson, solve_ivp
from scipy.io import loadmat

cfg=json.loads(Path('config.json').read_text())
def systems(u,t,x,weak):
    dx=x[1]-x[0]
    if not weak:
        v=u[1:-1]
        first=lambda z:(np.roll(z,-1,axis=-1)-np.roll(z,1,axis=-1))/(2*dx)
        second=(np.roll(v,-1,axis=-1)+np.roll(v,1,axis=-1)-2*v)/dx**2
        return np.stack([v,first(v),second,first(v*v/2)],axis=-1).reshape(-1,4),((u[2:]-u[:-2])/(t[2:]-t[:-2])[:,None]).ravel()
    modes=np.arange(1,13);k=2*np.pi*modes/(len(x)*dx)
    s=np.fft.rfft(u)[:,modes];sq=np.fft.rfft(u*u/2)[:,modes]
    features=np.stack([s,1j*k*s,-k*k*s,1j*k*sq],axis=-1)
    matrix=[];target=[]
    for start in range(0,len(t)-20,10):
        sec=slice(start,start+21);tt=t[sec];duration=np.ptp(tt);z=(tt-tt[0])/duration
        h=np.sin(np.pi*z)**2;hp=np.pi*np.sin(2*np.pi*z)/duration
        a=simpson(features[sec]*h[:,None,None],x=tt,axis=0)
        y=-simpson(s[sec]*hp[:,None],x=tt,axis=0)
        matrix.extend([a.real,a.imag]);target.extend([y.real,y.imag])
    return np.concatenate(matrix),np.concatenate(target)

def fit(A,y):
    best=np.inf
    for width in range(1,5):
        for terms in itertools.combinations(range(4),width):
            f=np.linalg.lstsq(A[:,terms],y,rcond=None)[0]
            rss=max(np.sum((y-A[:,terms]@f)**2),1e-10*(y@y))
            bic=len(y)*np.log(rss/len(y))+width*np.log(len(y))
            if bic<best:
                best=bic
                c=np.zeros(4);c[list(terms)]=f
    return c

def test_fields(n):
    x=-8+16*np.arange(n)/n
    k=np.arange(1,5)[:,None]*np.pi/8
    rng=np.random.default_rng(cfg['test_seed'])
    u=(rng.normal(size=(8,4))@np.cos(k*x)+rng.normal(size=(8,4))@np.sin(k*x))/4
    return u,np.cos(3*np.pi*x/8)

def reference(force):
    n=192;initial,f=test_fields(n)
    k=2*np.pi*np.fft.rfftfreq(n,16/n)
    def rhs(_,flat):
        v=flat.reshape(-1,n)
        spec=-.1*k*k*np.fft.rfft(v)-1j*k*np.fft.rfft(v*v/2)
        spec[:,n//3:]=0
        return (np.fft.irfft(spec,n)+force*f).ravel()
    sol=solve_ivp(rhs,(0,1),initial.ravel(),method='DOP853',rtol=1e-9,atol=1e-11,t_eval=[1])
    assert sol.success
    return sol.y[:,-1].reshape(-1,n)[:,::2]

def evaluate(c,force,truth):
    if c[2]<-1e-6:return None
    n=96;v,f=test_fields(n);dx=16/n
    def rhs(z):
        p2,p,m,m2=[np.roll(z,i,axis=-1) for i in (-2,-1,1,2)]
        dx1=(m2-8*m+8*p-p2)/(12*dx)
        dx2=(-m2+16*m-30*z+16*p-p2)/(12*dx**2)
        flux=(m2*m2-8*m*m+8*p*p-p2*p2)/(24*dx)
        return c[0]*z+c[1]*dx1+c[2]*dx2+c[3]*flux+force*f
    dt=.01
    for _ in range(100):
        a=rhs(v);b=rhs(v+dt*a/2);d=rhs(v+dt*b/2);e=rhs(v+dt*d)
        v+=dt*(a+2*b+2*d+e)/6
        if not np.isfinite(v).all() or abs(v).max()>100:return None
    return float(np.mean(np.linalg.norm(v-truth,axis=1)/np.linalg.norm(truth,axis=1)))

def main():
    raw=loadmat('burgers.mat')
    u=raw['usol'].real.T;t=raw['t'].ravel();x=raw['x'].ravel()
    truth=[reference(f) for f in (0,.1)]
    coeff_true=np.array([0,0,.1,-1])
    rows=[]
    for sigma in cfg['noise']:
        for seed in range(1 if sigma==0 else cfg['noise_seeds']):
            rng=np.random.default_rng(cfg['seed']+seed)
            obs=u+sigma*np.sqrt(np.mean(u*u))*rng.normal(size=u.shape)
            for weak in (False,True):
                c=fit(*systems(obs,t,x,weak))
                row=dict(noise=sigma,seed=cfg['seed']+seed,method='weak' if weak else 'point',support=int(np.array_equal(c!=0,coeff_true!=0)),coef_error=np.linalg.norm(c-coeff_true),free=evaluate(c,0,truth[0]),forced=evaluate(c,.1,truth[1]))
                row.update(zip(cfg['terms'],c));rows.append(row)
    with open('rows.csv','w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    result=dict(data_sha256=hashlib.sha256(Path('burgers.mat').read_bytes()).hexdigest(),reference_discretization_floor=[evaluate(coeff_true,f,v) for f,v in zip((0,.1),truth)],groups=[])
    for sigma,method in itertools.product(cfg['noise'],('weak','point')):
        vals=[r for r in rows if r['noise']==sigma and r['method']==method]
        result['groups'].append(dict(noise=sigma,method=method,n=len(vals),support=sum(r['support'] for r in vals),invalid=sum(r['free'] is None for r in vals),**{k:float(np.median(v)) if (v:=[r[k] for r in vals if r[k] is not None]) else None for k in ('coef_error','free','forced')}))
    Path('result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
