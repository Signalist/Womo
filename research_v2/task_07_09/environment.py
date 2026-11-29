"""Query-only training oracle and separately seeded evaluation suite."""
import time
import numpy as np
from scipy.stats import qmc
from physics import coordinates,evolve,initial,rel

def rng(seed,stream,key=0):
    return np.random.default_rng(np.random.SeedSequence([seed,stream,key]))

def pool(seed):
    scramble=int(rng(seed,20).integers(2**31))
    return qmc.Sobol(6,scramble=True,seed=scramble).random_base2(8)

def physical(seed,family,level):
    g=rng(seed,10,0 if family=='burgers' else 1)
    c=np.zeros(7);c[0]=g.uniform(.035,.08)
    if family=='burgers':
        c[1]=-g.uniform(.65,1.1)
        extras=[(3,-g.uniform(.2,.55)),(4,g.uniform(.22,.5))]
    else:
        c[2]=g.uniform(.65,1.15);c[3]=-g.uniform(.6,1.1)
        extras=[(1,-g.uniform(.25,.65)),(5,g.uniform(.17,.38))]
    # Counterfactual tiers share base coefficients. Which B mechanism is present varies.
    j,v=extras[g.integers(2)]
    if level=='B':c[j]=v
    if level=='C':c[6]=g.uniform(.32,.65)
    return c

class Experiment:
    def __init__(self,designs,c,seed,n,sigma):
        self.designs=designs;self._c=c;self._seed=seed;self.n=n;self.sigma=sigma
        self.cache={}
    def ask(self,i):
        if i not in self.cache:
            start=time.perf_counter()
            u=initial(self.designs[i],self.n)
            traj=evolve(u,self._c,np.zeros(self.n),.03,12,6 if self.n==96 else 12)
            obs=traj[:,::self.n//48]+rng(self._seed,30,int(i)).normal(0,self.sigma,(13,48))
            self.cache[i]=(obs,time.perf_counter()-start)
        return self.cache[i]

class Evaluator:
    def __init__(self,c,seed,n=192):
        self.tests=[]
        for d in rng(seed,40).random((4,6)):
            for mode,knob,amp in [('free',1.,0.),('forced',1.,.45),('parameter',1.45,.45)]:
                x=coordinates(n);f=amp*np.sin(2*x+1.1);coef=c.copy();coef[0]*=knob
                truth=evolve(initial(d,n),coef,f,.05,12,40)[:,::n//96]
                self.tests.append((mode,knob,f[::n//96],truth))
    def score(self,c):
        by={k:[] for k in ('free','forced','parameter')};fail=0
        for key,knob,f,truth in self.tests:
            model=np.r_[c,0.];model[0]*=knob
            p=evolve(truth[0],model,f,.05,12,10)
            err=rel(p[1:],truth[1:])
            if not np.isfinite(err) or err>10:
                fail+=1;err=10.
            by[key].append(err)
        return {k:float(np.mean(v)) for k,v in by.items()},fail
