"""Independent finite truth tables for the width theorem and scalar lower bound."""
from itertools import combinations, product
import numpy as np
from scipy.optimize import linprog
from qualify import risk
from decision import candidates, width_plan, conic_value

rng = np.random.default_rng(92227)
for i in range(120):
    n = 6
    lo = rng.uniform(.5, 2., n)
    hi = lo + rng.uniform(.1, 1., n)
    k = 1 + i % 4
    tol = rng.uniform(.03, .5)
    plan = width_plan(lo, hi, k, tol)
    def width(ids):
        upper = hi.copy()
        upper[list(ids)] = lo[list(ids)]
        return risk(upper,k) - risk(lo,k)
    optimum = next(size for size in range(n+1) if any(width(s) <= tol for s in combinations(range(n), size)))
    assert len(plan) == optimum and width(plan) <= tol + 1e-12
    # Enumerate every endpoint assignment to the chosen coordinates.
    gaps = []
    for bits in product([0, 1], repeat=len(plan)):
        lower, upper = lo.copy(), hi.copy()
        upper[plan] = lower[plan] = np.where(bits, hi[plan], lo[plan])
        gaps.append(risk(upper,k) - risk(lower,k))
    assert np.isclose(max(gaps), width(plan))
    # Independent dense random spring oracle for positive-cone inequalities.
    sources = rng.uniform(.3, 2., (4,n))
    w = rng.dirichlet(np.ones(n))
    y = 1/(sources@w)
    target = rng.uniform(.3, 2., n)
    rel = (sources/target).T
    val = 1/(target@w)
    assert conic_value(1/rel,y) <= val+1e-10 and val <= 1/conic_value(rel,1/y)+1e-10

for n in (8,16,32,64,128,512):
    # At the uniform accepting transcript, maximize the hidden weight of a
    # remaining spring under normalization and all previous scalar answers.
    tau = 1.2
    m = int(np.ceil(2*n/3))
    for q in (0, m-1, m):
        # Sum of first q queried entries is q/n. Exchangeability lets us
        # represent remaining weights by one distinguished entry and the rest.
        lp = linprog([-1.,0.],A_eq=[[1.,1.]],b_eq=[1-q/n],bounds=(0,None))
        assert lp.success
        worst = 1/(1+lp.fun/2)
        assert (worst > tau+1e-10) == (q<m)
    assert 1+1/n < tau
    # Four groups of size at most ceil(n/4) show the off-catalogue boundary.
    assert np.ceil(n/4)/n < 1/3
print('PASS: 120 exact minimax plans and endpoint assignments, 120 conic enclosures, 6 hidden-network sizes.')
# For every q just short of the bound an explicitly positive second world has
# the identical transcript and fails all supported tail-size thresholds.
for n in (8,16,32,64,128,512):
    q = (2*n+2)//3-1
    theta = np.full(n,1/n)
    mass = (n-q)/n
    spike = (mass+1/3)/2
    theta[q] = spike
    theta[q+1:] = (mass-spike)/(n-q-1)
    assert np.min(theta)>0 and np.isclose(sum(theta),1)
    c = 1/(1-theta/2)
    assert np.all(c[:q]==1/(1-1/(2*n)))
    for k in range(1,(n-1)//5+1):
        assert 1+1/n < 1+1/(5*k) < risk(c,k)
# A conic mixture improves strictly over either single-source certificate.
a = np.array([[1.,2.],[2.,1.]])
source_scores = 1/(a@np.array([.5,.5]))
ratios = a.T/1.5
conic_upper = 1/conic_value(ratios,1/source_scores)
ratio_upper = min(source_scores*ratios.max(axis=0))
assert np.isclose(conic_upper,2/3) and conic_upper < ratio_upper
print('PASS: strictly positive indistinguishable alternatives across tail sizes and a strict conic gain.')
