"""Compare the minimax witness with two classical choices using the same 33 targets."""
import argparse
import gzip
import json
from math import isqrt
from time import process_time

import numpy as np
from scipy.optimize import minimize

from compromise import Program, partition
from compromise_verify import ALLOCATION, COLS, HERE, Q, UNIT, allocation, ceil_div, risk_intervals
from local import loads, support

DUAL_SCALE = 2**52


def regret(mass, b, x, targets):
    low, high = risk_intervals(mass,b,x)
    return [max(0,max(a-hi for a,(_,hi) in zip(low,targets,strict=True))),
            max(a-lo for a,(lo,_) in zip(high,targets,strict=True))]


def quadratic_error(mass, b, x, v, scale):
    # The affine support at v can be minimized by one region-wise scan.
    raw = loads(mass,b,x)
    assert len(v)==len(raw) and scale>0
    d = x['denominator']*Q
    linear = sum(a*z for a,z in zip(v,raw))-x['denominator']*support(mass,b,v)
    assert linear>=0
    square = sum((a*scale-z*d)**2 for a,z in zip(raw,v))+2*scale*d*linear
    # Twice the square root of the twice-objective-gap bounds every tail error.
    radicand = 4*UNIT**2*square
    floor = isqrt(radicand)
    return ceil_div(floor+int(floor*floor!=radicand),d*scale)


def measure(row, opt, trial):
    mass,b = row['mass'],row['background']
    original = row['arms']['full']['allocation']
    if trial['type']=='common':
        raw = loads(mass,b,original)
        assert opt['bounds']==[0,0] and quadratic_error(mass,b,original,raw,Q*original['denominator'])==0
        return dict(aggregate=[0,0],minnorm=[0,0],error=0)
    bounds = opt['tail_bounds']
    a = regret(mass,b,original,bounds)
    x = allocation(trial['x'])
    distance_error = quadratic_error(mass,b,x,trial['v'],DUAL_SCALE)
    lo,hi = regret(mass,b,x,bounds)
    return dict(aggregate=a,minnorm=[max(0,lo-distance_error),hi+distance_error],error=distance_error)


def quadratic(row):
    pr = Program(row)
    old = row['arms']['full']['allocation']
    full = np.array(old['numerators'],dtype=float)/(old['denominator']*Q)
    inc, groups = pr.inc.toarray(),pr.groups.toarray()
    def objective(x):
        y=inc@x+pr.background
        return .5*(y@y),inc.T@y
    result = minimize(objective,full[pr.use],method='SLSQP',jac=True,
                      constraints=[dict(type='eq',fun=lambda x:groups@x-pr.active_mass,
                                        jac=lambda x:groups)],bounds=[(0,None)]*inc.shape[1],
                      options={'ftol':1e-15,'maxiter':250})
    x = result.x if np.all(np.isfinite(result.x)) else full[pr.use]
    # Remove directions with vanishing weight, project onto the proposed affine face,
    # then round a feasible primal and certify against every footprint, including omitted ones.
    best = None
    for tol in (1e-11,1e-9,1e-7,1e-5):
        shares = np.zeros_like(x)
        bases, extra = [], []
        for group,total in zip(groups,pr.active_mass):
            ids = np.flatnonzero(group)
            ref = ids[np.argmax(x[ids])]
            active = ids[(x[ids]>tol)&(ids!=ref)]
            shares[active] = x[active]
            shares[ref] = total-sum(x[active])
            bases.extend([ref]*len(active))
            extra.extend(active)
        y = pr.background+inc@shares
        if extra:
            dirs = inc[:,extra]-inc[:,bases]
            adj = np.linalg.lstsq(dirs,-y,rcond=1e-12)[0]
            shares[extra] += adj
            np.add.at(shares,bases,-adj)
            y += dirs@adj
        nums = np.zeros(len(pr.use))
        nums[pr.use] = shares
        offset = 0
        feasible = []
        for q, cols in zip(pr.mass,COLS):
            feasible.extend(partition(nums[offset:offset+len(cols)],q*ALLOCATION))
            offset += len(cols)
        v = np.rint(y*DUAL_SCALE).astype('int64').tolist()
        error = quadratic_error(pr.mass,pr.b,allocation(feasible),v,DUAL_SCALE)
        if best is None or error<best[0]:
            best = (error,dict(type='quadratic',x=feasible,v=v,solver_status=int(result.status)))
    return best[1]


def inputs():
    rows = json.loads((HERE/'taper.json').read_text())['rows']
    with gzip.open(HERE/'compromise.json.gz','rt') as stream:
        study = json.load(stream)['rows']
    return zip(rows,study,strict=True)


def main(verify_only):
    path = HERE/'compromise-controls.json.gz'
    if verify_only:
        with gzip.open(path,'rt') as stream:
            stored = json.load(stream)['rows']
        for (row,opt),trial in zip(inputs(),stored,strict=True):
            assert (row['rock'],row['i'])==(trial['rock'],trial['i'])
            assert measure(row,opt,trial)==trial['comparison']
        print('Verified classical control bounds against all 144 sets of individual tail risks.')
        return
    start = process_time()
    records = []
    for row,opt in inputs():
        if opt['type']=='common':
            trial = dict(type='common')
        elif process_time()-start < 238:
            trial = quadratic(row)
        else:
            old = row['arms']['full']['allocation']
            nums = []
            off = 0
            for q, cols in zip(row['mass'],COLS):
                nums.extend(partition(old['numerators'][off:off+len(cols)],q*ALLOCATION))
                off += len(cols)
            trial = dict(type='fallback',reason='CPU cap',x=nums,v=[0]*len(row['background']))
        trial.update(rock=row['rock'],i=row['i'],comparison=measure(row,opt,trial))
        records.append(trial)
    data = dict(cpu_s=process_time()-start,rows=records)
    out = gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0)
    assert len(out)<=5*1024**2
    path.write_bytes(out)
    main(True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
