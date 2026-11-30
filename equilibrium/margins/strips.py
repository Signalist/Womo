"""Independently charged region, ordered, scalar and full-field qualification."""
import json
from time import perf_counter
import numpy as np
from coverage import OrderedCover
from service import HERE,volume,write
from strip_model import (COLUMNS,DELTA,G,GRID,GROUP,K,MAPS,N,Pressure,Reference,WEAK,X,specimen,tail)

ARMS = ('scalar','regional','ordered','full')
PAD = 2e-10

class Library:
    def __init__(self,arm):
        if arm=='scalar':
            cols = [np.arange(N)]
            self.groups = np.zeros(N*N,dtype=int)
        elif arm=='full':
            cols = [np.array([i]) for i in range(N)]
            self.groups = X.ravel()
        else:
            cols,self.groups = COLUMNS,GROUP
        self.count = len(cols)
        self.tables = {}
        indices = np.array([np.pad(g,(0,max(map(len,cols))-len(g)),mode='edge') for g in cols])
        valid = np.arange(indices.shape[1])[None,:]<np.array(list(map(len,cols)))[:,None]
        maps = np.where(np.arange(N)[:,None,None]==indices,WEAK,1.)
        for source in range(-1,N):
            ratios = maps if source<0 else maps/maps[source]
            q = 1/ratios
            local_tail = np.partition(q,-K,axis=0)[-K:].mean(axis=0).max(axis=1)
            cover = OrderedCover(cols,N,source) if arm=='ordered' else None
            self.tables[source] = (ratios.max(axis=-1),q.max(axis=-1),local_tail,
                (ratios*valid).sum(axis=-1)/valid.sum(axis=-1),ratios,cover)

def qualify(solver,mat,arm,target,lib,*,physical_bounds=None):
    start = perf_counter()
    lo,hi = np.zeros(N),np.full(N,np.inf)
    low,high = 1/(1-(1-WEAK)/N),1+DELTA/K
    paths = []
    source = -1
    while True:
        c,en = solver.solve(mat if source<0 else mat*MAPS[source])
        if source<0:
            scale = c
            if physical_bounds is not None:
                # The fixed-flow fixture supplies pressures and an absolute pump ceiling.
                lo = physical_bounds[0]/scale-PAD
                hi = physical_bounds[1]/scale+PAD
                target = target/scale
        c /= scale
        if arm=='scalar':
            mass = np.array([c])
        else:
            mass = np.bincount(lib.groups,weights=en/scale,minlength=lib.count)
        max_r,max_q,local,avg,ratios,cover = lib.tables[source]
        lo = np.maximum(lo,c*c/(max_r@mass)-PAD)
        hi = np.minimum(hi,max_q@mass+PAD)
        lo = np.maximum(lo,1-PAD)
        if source>=0:
            lo[source],hi[source] = c-PAD,c+PAD
        low = max(low,tail(lo))
        high = min(high,tail(hi),local@mass+PAD,(N+DELTA-lo.sum()+K*tail(lo))/K+PAD)
        if low-PAD<=target<high+PAD:
            # One supporting plane of the shared parallel lower objective.
            denominators = avg@mass
            scores = c*c/denominators
            active = np.argpartition(scores,-K)[-K:]
            grad = -(c*c*ratios[active]/denominators[active,None,None]**2).mean(axis=0)
            low = max(low,2*scores[active].mean()+grad.min(axis=-1)@mass-PAD)
            if cover is not None and low-PAD<=target<high+PAD:
                high = min(high,cover.value(mass,K,WEAK)+PAD)
        paths.append([source,float(low),float(high),float(c)])
        if low-PAD>target or high+PAD<=target:
            break
        used = {item[0] for item in paths}
        pending = [i for i in range(N) if i not in used]
        if not pending:
            raise ArithmeticError('threshold within numerical guard after all purchases')
        source = pending[int(np.argmax(hi[pending]))]
    return dict(yes=bool(high+PAD<=target),path=paths,online_s=perf_counter()-start)

def main():
    targets = json.loads((HERE/'strip-development.json').read_text())['thresholds']+GRID
    solver,reference = Pressure(),Reference()
    random = np.random.default_rng(209512)
    libraries,setup = {},{}
    for arm in ARMS:
        start = perf_counter()
        libraries[arm] = Library(arm)
        setup[arm] = perf_counter()-start
    rows = []
    for core in ('berea','bei'):
        raw = volume(core)
        for i in range(32):
            a,meta = specimen(raw,core,i)
            scale = reference.score(a)
            truth = np.array([reference.score(a*m)/scale for m in MAPS])
            risk = tail(truth)
            experiments = []
            for target in targets:
                methods = {}
                for arm in random.permutation(ARMS):
                    run = qualify(solver,a,arm,target,libraries[arm])
                    assert run['yes']==(risk<=target)
                    assert all(lo-1e-11<=risk<=hi+1e-11 for _,lo,hi,_ in run['path'])
                    methods[str(arm)] = run
                ordered = [p[0] for p in methods['ordered']['path']]
                cheap = [p[0] for p in methods['regional']['path']]
                assert ordered==cheap[:len(ordered)]
                experiments.append(methods)
            rows.append(dict(core=core,id=i,**meta,scale=scale,truth=truth.tolist(),risk=risk,runs=experiments))
            if i%8==7:
                print(core,i,flush=True)
    write('strips.json',dict(arms=ARMS,thresholds=targets,seed=209512,setup_s=setup,rows=rows))

if __name__=='__main__':
    main()
