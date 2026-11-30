import numpy as np
from transport import Transport
from voxel_reference import effective
from scale import pillar
from volumes import PROPERTIES


def check():
    n=8
    m=Transport(n)
    images=np.zeros((4,n,n,n),dtype=np.uint8)
    images[1]=1
    images[2,4:]=1
    rng=np.random.default_rng(7280)
    images[3]=rng.integers(2,size=(n,n,n))
    for name in ('fiber','nmc'):
        g=m.materials(images,name)
        truth=np.array([effective(x,name) for x in images])
        for j,im in enumerate(images):
            a,b=m.brackets(m.solve(g[j]),g[j],g)
            assert np.all(a<=truth+1e-12) and np.all(b>=truth-1e-12)
            assert b[j]-a[j]<1e-6
            np.testing.assert_allclose(pillar(im,name),truth[j],atol=1e-10)
        k0,k1=PROPERTIES[name]
        serial=0 if k0*k1==0 else 2/(1/k0+1/k1)
        np.testing.assert_allclose(truth[:3],[k0,k1,serial],atol=1e-10)
    print('Homogeneous, series-layer, disconnected, self and cross-material enclosures passed.')


if __name__=='__main__':check()
