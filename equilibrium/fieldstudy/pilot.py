import json
from time import perf_counter
import numpy as np
from volumes import HERE,NAMES,volume,tickets,masks
from voxel_reference import effective
from transport import Transport


def run():
    n=20
    model=Transport(n)
    out={}
    for name in NAMES:
        a=volume(name)
        loc=tickets(name,a.shape,n)
        groups=[]
        for origin in loc[:4]:
            start=perf_counter()
            imgs=masks(a,origin,n)
            truth=np.array([effective(im,name) for im in imgs])
            library=model.materials(imgs,name)
            for j in (0,1):
                lo,hi=model.brackets(model.solve(library[j]),library[j],library)
                assert np.all(lo<=truth+1e-10) and np.all(hi>=truth-1e-10),(name,origin,lo,truth,hi)
                assert hi[j]-lo[j]<1e-6,(name,j)
            groups.append(dict(origin=origin,truth=truth.tolist(),seconds=perf_counter()-start))
        # Physical screen: high heat leakage, low pore conductance. Threshold from
        # development only. Floor avoids asking for numerically indistinguishable zero.
        adverse=[float(np.sort(x['truth'])[-2:].mean() if name=='fiber' else np.sort(x['truth'])[:2].mean()) for x in groups]
        threshold=max(.01,float(np.median(adverse)))
        out[name]=dict(shape=a.shape,solid_fraction=float(a.mean()),groups=groups,threshold=threshold)
        print(name,a.shape,a.mean(),adverse,threshold,flush=True)
    (HERE/'pilot.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    run()
