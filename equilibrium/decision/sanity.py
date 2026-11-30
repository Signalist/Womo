"""Check joint upper attainment and the lower supporting plane without an FE oracle."""
import itertools
import numpy as np
from elastic import paired_bounds, risk, K, TAILS


def main():
    rng=np.random.default_rng(104704)
    for _ in range(24):
        ratios=np.exp(rng.uniform(-1,1,(12,2,3)))
        energy=rng.dirichlet([1.,2.])
        lower,upper,exact=paired_bounds(ratios,energy,1.,0.,1.03)
        # Independent enumeration over all vertices of the two regional simplices.
        vertices=[]
        for i,j in itertools.product(range(3),repeat=2):
            vertices.append(risk(energy[0]/ratios[:,0,i]+energy[1]/ratios[:,1,j],K))
        expected=max(vertices)
        exact_formula=(np.max((1/ratios)[TAILS].mean(axis=1),axis=2) @ energy).max()
        assert abs(exact_formula-expected)<2e-12 and upper>=expected-2e-12
        if exact:
            assert abs(upper-expected)<2e-9
        for _ in range(60):
            p=energy[:,None]*rng.dirichlet(np.ones(3),size=2)
            parallel=1/(ratios*p).sum(axis=(1,2))
            series=(p/ratios).sum(axis=(1,2))
            assert lower<=risk(parallel,K)+1e-12 and upper>=risk(series,K)-1e-12
    print('24 sharp upper vertex enumerations and 1440 primal/dual allocations checked.')


if __name__=='__main__':
    main()
