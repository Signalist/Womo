import itertools
import numpy as np
from multigoal import independent_opt
from qualify import risk
rng=np.random.default_rng(907)
for t in range(150):
    n=8
    k=1+t%4
    j=rng.uniform(1,5,n)
    l=j*rng.uniform(.6,1.,n)
    h=j*rng.uniform(1.,1.6,n)
    tau=risk(j,k)*rng.uniform(.8,1.2)
    ans=independent_opt(l,h,j,k,tau)
    for nobs in range(n+1):
        done=False
        for ids in itertools.combinations(range(n),nobs):
            low,high=l.copy(),h.copy()
            low[list(ids)]=high[list(ids)]=j[list(ids)]
            if risk(low,k)>tau or risk(high,k)<=tau:
                done=True
                break
        if done:
            break
    assert ans==nobs,(t,ans,nobs)
for i in range(100):
    p=rng.dirichlet(np.ones(7))
    r=np.exp(rng.normal(size=7))
    lo=1/(p@r)
    hi=p@(1/r)
    # Unit terminal force. Parallel branches have stiffness p.
    # Series springs have reference compliance p.
    assert np.isclose(lo,1/sum(p*r)) and np.isclose(hi,sum(1/(r/p)))
    assert hi/lo<=np.cosh(np.ptp(np.log(r))/2)**2+1e-9
# Two clusters of parallel springs. Static nominal bound cannot certify
# cluster B. A query at its first member certifies every member.
for n in [8,32,128,512]:
    q=n//2
    z=np.linspace(-.004,.004,q)
    samples=np.r_[np.column_stack([2+z,1-z]),np.column_stack([1+z,2-z])]
    a0=samples[0]
    j=np.ones(n)/3
    p=a0/a0.sum()
    hi=j[0]*((a0/samples)@p)
    lo=j[0]/((samples/a0)@p)
    opt=independent_opt(lo,hi,j,1,.35)
    assert opt==q
    b=samples[q]
    hi=np.minimum(hi,j[q]*((b/samples)@(b/b.sum())))
    assert max(hi)<.35
print('150 combinatorial certificate checks, 100 sharpness checks, four query separations')
