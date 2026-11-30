"""Independent small-case enumeration of the pre-solve minimax claims."""
from itertools import product
import numpy as np
from select_record import CataloguePlan, PATTERNS, tiles, select
from service import time_choice


def explicit(b, parts):
    """Try each material source/target and each concentrated energy allocation."""
    worst = 1.
    for source,target in product(b,repeat=2):
        r=target/source
        for group in parts:
            z=r[group]
            for x in z:
                # Signed endpoint movements relative to an elemental observation.
                worst=max(worst,z.max()/x,x/z.min())
    return worst-1


def groups(t,codes):
    return [tile[pattern==i] for tile,pattern in zip(t,PATTERNS[list(codes)]) for i in set(pattern)]


def check():
    rng = np.random.default_rng(6971)
    t = tiles(2)
    b = np.vstack([np.ones(8),np.exp(rng.normal(size=(2,8)))])
    planner = CataloguePlan(b[1:],2)
    possible = []
    for codes in product(range(15),repeat=2):
        g=groups(t,codes)
        possible.append((len(g),explicit(b,g)))
    for cap in range(2,9):
        layout=planner.cap(cap)
        best=min(d for n,d in possible if n<=cap)
        actual=explicit(b,groups(t,layout.codes))
        np.testing.assert_allclose([actual,np.expm1(layout.log_error)],[best,best],atol=3e-12)
    for eps in (0.,.2,.7,3.,10.,100.):
        assert planner.tolerance(eps).count==min(n for n,d in possible if d<=eps)
    a=np.ones((3,8))
    assert select(a,2,epsilon=0).values==2
    a[0,t[0,1]]=np.nextafter(1.,2.)
    assert select(a,2,epsilon=0).values==3
    assert select(b[1:],2,scope='fixed',cap=4).kind=='project'
    assert time_choice(b,2,'reuse',np.inf)[0].kind=='full'
    for kw in (dict(cap=1),dict(cap=2,epsilon=.01),dict(epsilon=-1)):
        try:
            select(b,2,**kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    print('Passed explicit two-tile minimax enumeration, tolerance, precision, cap and routing checks.')


if __name__=='__main__':
    check()
