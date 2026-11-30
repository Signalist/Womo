from propose import problem,proposals
from validation import Validator
from qualify import field,intervals,coercivity,risk
from decision import candidates,decision
from multigoal import choose
import numpy as np

for i in range(8):
    seed=92000+i
    fam=['iid','clamp','localized','load'][i%4]
    c,s,k=problem(12,seed,fam)
    c.lam=coercivity(c)
    rho=proposals(seed,fam,'galerkin',16,[16])[0]['rho']
    base=1e-9+(1-1e-9)*rho**3
    young=c.maps*base
    inv=1/young
    scale=np.sqrt(inv.max(axis=1)/c.lam)
    v=Validator(12,s).band_values(rho,c.maps,c.Z)
    nominal=field(c,base)
    for k in [1,3,6]:
        counts=[]
        for tol in [.99,1.01,.95,1.05]:
            target=risk(v,k)*tol
            lo,hi=intervals(nominal,young,inv,scale,'transport')
            p=np.ones(len(v),bool)
            budget=int(candidates(lo,hi,p,k,target).sum())
            while decision(lo,hi,k,target) is None:
                j=choose(lo,hi,k,p,'width')
                assert candidates(lo,hi,p,k,target)[j]
                l,h=intervals(field(c,young[j]),young,inv,scale,'transport')
                lo=np.maximum(lo,l); hi=np.minimum(hi,h);p[j]=False
            assert decision(lo,hi,k,target)==(tol>=1) and sum(~p)<=budget
            counts.append((budget,int(sum(~p))))
        print(seed,k,counts)
