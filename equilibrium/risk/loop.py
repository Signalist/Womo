from time import perf_counter,process_time
import numpy as np
from scipy.ndimage import label
from policies import Policy
from physical import oc


def connection(rho,ny,support):
    field,_=label(rho.reshape(ny,2*ny)>=.25)
    rows=np.arange(ny)/ny<support-1e-12
    anchored=np.unique(field[rows,0])
    anchored=anchored[anchored>0]
    parts=[]
    for side,center in [(field[:,-1],.8),(field[:,-1],.22),(field[-1,:],.45),(field[0,:],.68)]:
        mid=(np.arange(len(side))+.5)/len(side)
        b=side[np.abs(mid-center)<=.125]
        parts.append((bool(np.any(np.isin(b,anchored))),bool(np.all(np.isin(b,anchored)))))
    return [all(v[i] for v in parts) for i in (0,1)]


def optimize(cat,k,kind,steps,initial=None):
    clock=perf_counter()
    cpu=process_time()
    x=np.full(cat.n,cat.sys.volume) if initial is None else initial.copy()
    p=Policy(kind,k)
    trace=[]
    designs=[]
    for t in range(steps):
        t0=perf_counter()
        v,g,active,ambiguous=p.run(cat,x)
        dt=perf_counter()-t0
        now=perf_counter()-clock
        trace.append(dict(value=float(v),active=active,ambiguous=ambiguous,solves=cat.solves,
                          seconds=now,cpu=process_time()-cpu,oracle_seconds=dt))
        designs.append(x.copy())
        if t+1<steps:
            x=oc(cat.sys.mesh,x,g)
    return trace,np.array(designs)
