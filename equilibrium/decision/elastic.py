"""Threshold tests using a single feasible energy allocation for the whole tail."""
import argparse
import itertools
import json
import sys
from pathlib import Path
from time import perf_counter, process_time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'resolution'))
from fixed import run_rows
from propose import problem, proposals
from qualify import field, risk, coercivity, intervals
from validation import Validator

N, K = 12, 3
TAILS = np.array(list(itertools.combinations(range(N), K)))
FAMILIES = ('iid', 'clamp', 'localized', 'load')


def groups(values, quadrants):
    """The last dimension is row-major (y, x)."""
    side = 2 if quadrants else 1
    ny = int(np.sqrt(values.shape[-1]//2))
    assert 2*ny*ny == values.shape[-1] and ny%side == 0
    shape = (*values.shape[:-1], side, ny//side, side, 2*ny//side)
    return values.reshape(shape).swapaxes(-3,-2).reshape(*values.shape[:-1], side**2, -1)


def paired_bounds(ratios, energy, work, correction, target):
    """Compute a feasible dual lower bound, and an upper with an inexpensive first test."""
    mass = energy.sum()
    # A subgradient at the distribution uniform inside each released group.
    denominators = ratios.mean(axis=2) @ energy
    active = np.argpartition(work**2 / denominators, -K)[-K:]
    slope = -(work**2 * ratios[active] / denominators[active,None,None]**2).mean(axis=0)
    lower = (2*(work**2/denominators[active]).mean() + slope.min(axis=1) @ energy)
    lower = lower*(1-2e-10)-1e-10
    inv = 1/ratios
    relaxed = np.partition(inv, -K, axis=0)[-K:].mean(axis=0).max(axis=1) @ energy
    assert mass > 0
    def guard(upper):
        return upper*(1+3e-10) + correction + 1e-10
    if guard(relaxed) <= target or lower > target:
        return lower, guard(relaxed), False
    extreme = inv[TAILS].mean(axis=1).max(axis=-1)
    return lower, guard(float((extreme @ energy).max())), True


def deploy(cat, base, k, target, mode, quadrants):
    start = perf_counter()
    young = cat.maps*base
    scale = np.sqrt((1/young).max(axis=1)/cat.lam)
    lo, hi = np.zeros(N), np.full(N, np.inf)
    j = -1
    ids, exact_calls, records = [], 0, []
    low_tail, high_tail = 0., np.inf
    while True:
        ids.append(j)
        source = base if j < 0 else young[j]
        data = field(cat, source)
        if mode == 'full':
            a,b = intervals(data, young, 1/young, scale, 'full')
        else:
            ratios = groups(young/source, quadrants)
            energy = groups(source*data.primal, quadrants).sum(axis=-1)
            denominator = ratios.max(axis=-1) @ energy
            raw = (1/ratios.min(axis=-1)) @ energy
            guard = data.resid * scale
            a = data.work**2/denominator*(1-1e-10)-1e-11
            b = (np.sqrt(raw)*(1+1e-10)+guard)**2+1e-11
        lo,hi = np.maximum(lo,a),np.minimum(hi,b)
        boxlo,boxhi = risk(lo,k),risk(hi,k)
        low_tail,high_tail = max(low_tail,boxlo),min(high_tail,boxhi)
        if mode == 'joint' and low_tail <= target < high_tail:
            correction = float(np.max(2*(1+1e-10)*np.sqrt(raw)*guard+guard**2))
            l,h,expensive = paired_bounds(ratios,energy,data.work,correction,target)
            low_tail,high_tail = max(low_tail,l),min(high_tail,h)
            exact_calls += expensive
        records.append([low_tail,high_tail,boxlo,boxhi])
        if low_tail > target or high_tail <= target:
            break
        pending = np.ones(N,dtype=bool)
        pending[[i for i in ids if i>=0]] = False
        assert pending.any()
        j = int(np.argmax(np.where(pending,hi,-np.inf)))
    return dict(ids=ids,records=records,accept=bool(high_tail<=target),exact_calls=exact_calls,
                seconds=perf_counter()-start)


def experiment(seed, i):
    start,cpu = perf_counter(),process_time()
    family=FAMILIES[i%4]
    defect = i//4%2 == 1
    cat,support,_ = problem(12,seed,family,N)
    design = proposals(seed,family,'galerkin',16,[16],count=N)[0]
    rho = design['rho']
    base = 1e-9+(1-1e-9)*rho**3
    if defect:
        y,x = np.indices((12,24))
        # Three rows of four patches; each patch has 4 by 6 cells.
        patch = ((y//4)*4+x//6).ravel()
        cat.maps = np.where(np.arange(N)[:,None]==patch, .35, 1.)
    validator = Validator(12,support)
    values = validator.band_values(rho, np.vstack([np.ones(cat.n),cat.maps]),cat.Z)
    truth = risk(values[1:],K)
    delta = (-.05,-.01,.01,.05)[i//8%4]
    targets = {'near': truth*(1+delta)}
    if defect:
        targets['declared'] = 1.65*values[0]
    before=perf_counter()
    cat.lam = coercivity(cat)
    calibration = perf_counter()-before
    output={}
    rng=np.random.default_rng(seed+370011)
    for name,target in targets.items():
        modes = [('box1','box',False),('joint1','joint',False),('box4','box',True),
                 ('joint4','joint',True),('full','full',False)]
        checks={}
        for pos in rng.permutation(len(modes)):
            label,mode,quad=modes[pos]
            checks[label]=row=deploy(cat,base,K,target,mode,quad)
            assert row['accept']==(truth<=target)
            for low,high,_,_ in row['records']:
                assert low <= truth+1e-8 and high >= truth-1e-8 and low <= high
        for g in ('1','4'):
            a,b=checks['joint'+g]['ids'],checks['box'+g]['ids']
            assert a==b[:len(a)]
        output[name]=dict(target=float(target), checks=checks)
    return dict(seed=seed,family=family,defect=defect,delta=delta,scores=values.tolist(),
                risk=truth,targets=output,proposer=design['coarse'],audits=N+1,
                online=cat.solves,calibration=calibration,wall=perf_counter()-start,cpu=process_time()-cpu)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dev', action='store_true')
    p.add_argument('--output',type=Path,default=HERE)
    a=p.parse_args()
    run_rows(a.output/('pilot_elastic.json' if a.dev else 'elastic.json'),103900 if a.dev else 104000,
             8 if a.dev else 128, experiment)
