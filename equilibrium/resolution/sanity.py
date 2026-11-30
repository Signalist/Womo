"""Finite checks of sharp endpoints, grouped lower bounds and the pivot witness."""
from itertools import combinations, product
import math
import numpy as np
from blocks import pivotal_count, Partition, Observation
from qualify import risk, field, intervals
from propose import problem

rng = np.random.default_rng(95077)
for _ in range(100):
    ratios = rng.uniform(.3,2.,(3,3))
    mass = rng.dirichlet([1,1,1])
    vertices = [ratios[np.arange(3),v] for v in product(range(3),repeat=3)]
    assert np.isclose(min(1/(mass@v) for v in vertices),1/(mass@ratios.max(1)))
    assert np.isclose(max(mass@(1/v) for v in vertices),mass@(1/ratios.min(1)))
    n=6
    lo=rng.uniform(.1,1,n)
    hi=lo+rng.uniform(.1,1,n)
    k=int(rng.integers(1,n+1))
    target=rng.uniform(risk(lo,k),risk(hi,k))
    b=pivotal_count(lo,hi,k,target)
    a=sum(hi[j]>=np.partition(lo,-k)[-k] and
          hi[j]+sum(sorted(np.delete(hi,j),reverse=True)[:k-1])>=k*target for j in range(n))
    assert 0<=b<=a<=n
    if k==1:
        assert b==sum(hi>target)
for n in (6,7,8,9):
    for sizes in ((n,), (2,n-2), (2,2,n-4)):
        group=np.repeat(np.arange(len(sizes)),sizes)
        optimum=n
        for q in range(n+1):
            for seen in combinations(range(n),q):
                pending=np.ones(n,bool)
                pending[list(seen)]=False
                # Extreme allocation of all remaining group mass to one spring.
                rem=np.bincount(group[pending],minlength=len(sizes))/n
                largest=max([1/n,*rem])
                if 1/(1-largest/2)<=1.2+1e-14:
                    optimum=q
                    break
            if optimum==q:
                break
        assert optimum==sum(max(0,b-n//3) for b in sizes)
cat,_,_=problem(12,95000,'iid')
source=cat.maps[0]
w=field(cat,source)
inv=1/cat.maps
scale=np.sqrt(inv.max(1))
expected=intervals(w,cat.maps,inv,scale,'transport')
part=Partition(12,'full')
actual=part.bounds(Observation(w.primal*source,w.work,w.resid,source),cat.maps,inv,scale)
assert all(np.allclose(a,b,rtol=2e-14,atol=1e-12) for a,b in zip(expected,actual))
print('PASS: 100 partial-energy extrema and pivotal bounds; 12 exhaustive grouped transcript optima; singleton identity.')
