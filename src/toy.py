"""Linear nuisance-state diagnostic. KF is also the exact Gaussian unscented solution here."""
import numpy as np
import pandas as pd
from itertools import product
from pathlib import Path
from stats import interval

def obs_case(i,case):
    rng=np.random.default_rng(i)
    a=np.r_[np.tile([1.,-1.],12),np.full(4,.8),np.tile([1.,-1.],6)]
    phase=np.arange(len(a)+1)%2
    crossed=((np.arange(len(a)+1)+1)//2)%2
    m=crossed.copy()
    if case in ('layout','both'):m[:16]=phase[:16]
    if case=='confounded':m=phase
    g=np.ones(len(a))
    if case in ('physical','both'):g[16:]=1.7
    if case=='confounded':g[:]=1.5
    x=np.empty((len(a)+1,2)); x[0]=rng.normal(0,.6,2)
    if case=='initial':x[0]+=[1.,-.8]
    x[1:]=x[0]+np.cumsum(.25*g*a)[:,None]
    y=x[np.arange(len(x)),m]+rng.normal(0,.05,len(x))
    return x,a,g,m,y

def simulate(i,case,method,q):
    x,a,g,m,y=obs_case(i,case)
    rng=np.random.default_rng([813,i])
    mean=np.array([0.,0.,1.]);P=np.diag([.6**2,.6**2,.4**2])
    ens=rng.multivariate_normal(mean,P,size=96)
    records=[]
    for t in range(len(a)):
        if t:
            F=np.eye(3);F[:2,-1]=.25*a[t-1]
            mean=F@mean;P=F@P@F.T+np.diag([.002**2,.002**2,q*q])
            ens=ens@F.T+rng.normal(size=ens.shape)*[.002,.002,q]
        if method=='enkf':
            delta=ens-ens.mean(0)
            cross=delta.T@delta[:,m[t]]/(len(ens)-1)
            K=cross/(cross[m[t]]+.05**2)
            ens+=(y[t]+rng.normal(0,.05,len(ens))-ens[:,m[t]])[:,None]*K
            mean=ens.mean(0);P=np.cov(ens.T)
        elif method=='window':
            # Fresh independent arrival prior for each moving window, weighted linear least squares.
            lo=max(0,t-11)
            U=np.r_[0,np.cumsum(.25*a[lo:t])]
            X=np.column_stack((np.eye(2)[m[lo:t+1]],U))
            pp=np.diag([1/1.8**2,1/1.8**2,1/.4**2])
            W=np.linalg.inv(pp+X.T@X/.05**2)
            first=W@(X.T@y[lo:t+1]/.05**2+pp@np.array([0.,0.,1.]))
            T=np.eye(3);T[:2,-1]=U[-1]
            mean=T@first;P=T@W@T.T
        else:
            K=P[:,m[t]]/(P[m[t],m[t]]+.05**2)
            if method=='partial':K[-1]*=.35
            if method=='fixed':K[-1]=0
            mean+=K*(y[t]-mean[m[t]])
            I=np.eye(3);I[:,m[t]]-=K
            P=I@P@I.T+.05**2*np.outer(K,K)
        if t not in range(8,len(a)-3):continue
        # Predict future counterfactual sustained positive command from this prefix.
        truth=x[t]+g[t] # constant current physical state of nature over the hypothetical branch
        preds=[mean[:2]+mean[2],x[t]+mean[2],mean[:2]+g[t],x[t]+g[t]]
        records.append([t,abs(mean[-1]-g[t]),np.sqrt(P[-1,-1]),int(abs(mean[-1]-g[t])<=1.96*np.sqrt(P[-1,-1])),
                        *[np.mean((p-truth)**2) for p in preds]])
    return np.array(records)

def task(key):
    case,method=key
    candidates=(.02,.07,.16) if method in ('joint','partial','enkf') else (.0,)
    q=min(candidates,key=lambda v:np.mean([simulate(i,c,method,v)[:,4].mean() for c in ('initial','layout','physical','both','confounded') for i in range(100,108)]))
    rows=[]
    for i in range(200,264):
        d=simulate(i,case,method,q)
        selected=d[(d[:,0]>=16)&(d[:,0]<24)]
        rows.append(dict(case=case,method=method,id=i,q=q,mae=d[:,1].mean(),after_mae=selected[:,1].mean(),width=3.92*d[:,2].mean(),
                         coverage=d[:,3].mean(),forecast=d[:,4].mean(),state_oracle=d[:,5].mean(),parameter_oracle=d[:,6].mean(),both=d[:,7].mean()))
    return rows
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    keys=product(('initial','layout','physical','both','confounded'),('joint','partial','enkf','fixed','window'))
    with ProcessPoolExecutor(4) as pool:rows=[r for block in pool.map(task,keys) for r in block]
    pd.DataFrame(rows).to_csv('results/toy.csv',index=False)
