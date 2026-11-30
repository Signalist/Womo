"""Continuum resistance bounds from two exactly integrated admissible fields."""
import json
from fractions import Fraction
from time import process_time

import numpy as np

from development import K, proposals, section
from physics import HERE, N, Plenum
from service import volume

DYADIC = 2**20


def energy_at_unit_head(solver, codes, denominator, reciprocal):
    material = denominator / codes if reciprocal else codes / denominator
    p = solver.potential(material)
    nodal = np.append(p/p[0], 0.)[solver.nodes]
    values = np.rint(nodal * DYADIC).astype(np.int64)
    assert np.all(values[:, 0] == DYADIC) and np.all(values[:, -1] == 0)
    assert values.min() >= 0 and values.max() <= DYADIC
    horizontal, vertical = np.diff(values, axis=1), np.diff(values, axis=0)
    bottom, top = horizontal[:-1], horizontal[1:]
    left, right = vertical[:,:-1], vertical[:,1:]
    integral = bottom**2 + top**2 + bottom*top + left**2 + right**2 + left*right
    # Per-cell nonnegative terms <= 6*DYADIC²; their sum fits int64 up to 128² cells.
    assert integral.size <= 128**2 and np.all(integral >= 0)
    total = Fraction()
    for code in np.unique(codes):
        weight = Fraction(denominator, int(code)) if reciprocal else Fraction(int(code), denominator)
        total += weight * int(integral[codes == code].sum())
    return total / (3*DYADIC**2)


def endpoints(solver, codes, denom, factor):
    material = codes.repeat(factor, axis=0).repeat(factor, axis=1)
    lower = 1 / energy_at_unit_head(solver, material, denom, False)
    upper = energy_at_unit_head(solver, material.T, denom, True)
    assert lower <= upper
    return lower, upper


def encoded(f):
    return [f.numerator, f.denominator]


def audit():
    data = json.loads((HERE/'development.json').read_text())
    solvers = {f:Plenum(N*f) for f in (1,2,4)}
    lo, hi = endpoints(solvers[1], np.full((N,N),3,dtype=int), 2, 1)
    assert lo == hi == Fraction(2,3)
    raw = {core:volume(core) for core in ('berea','bei')}
    cpu = process_time()
    results = []
    calls, large = 2, 0
    for r in data['rows']:
        base, meta = section(raw[r['core']],r['core'],r['i'])
        assert r['hash'] == meta['hash']
        pixels = 4 if r['core']=='berea' else 9
        denom = 200*pixels
        bank = []
        for _,tile,a in proposals(base):
            unblocked = np.rint(a*(10*pixels)).astype(int)
            assert np.max(abs(unblocked/(10*pixels)-a)) < 1e-14
            history = []
            decision = None
            for factor, solver in solvers.items():
                if calls + 2*N > 40000 or (factor==4 and large + 2*N > 2048) or process_time()-cpu > 710:
                    break
                bounds = []
                for j in range(N):
                    codes = 20*unblocked
                    codes[:,j] = 7*unblocked[:,j]
                    bounds.append(endpoints(solver,codes,denom,factor))
                calls += 2*N
                large += 2*N*(factor==4)
                low = sum(sorted(b[0] for b in bounds)[-K:])/K
                high = sum(sorted(b[1] for b in bounds)[-K:])/K
                if history:
                    # Keep the best admissible prior trials as well.
                    low = max(low, Fraction(*history[-1]['lo']))
                    high = min(high, Fraction(*history[-1]['hi']))
                coarse = sorted(r['truth'][str(tile)][1:])[-K:]
                assert sum(coarse)/K <= float(high)+1e-10
                if factor == 1:
                    assert abs(sum(coarse)/K - float(low)) < 1e-7
                history.append(dict(n=N*factor, lo=encoded(low), hi=encoded(high)))
                decision = True if high <= 1 else False if low > 1 else None
                if decision is not None:
                    break
            bank.append(dict(tile=tile, verdict=decision, bounds=history))
        results.append(dict(core=r['core'], i=r['i'], bank=bank))
        print(r['core'],r['i'],flush=True)
    result = dict(solves=calls, large_solves=large, cpu_s=process_time()-cpu, rows=results)
    path = HERE/'enclosures.tmp'
    path.write_text(json.dumps(result,separators=(',',':'))+'\n')
    path.replace(HERE/'enclosures.json')


if __name__ == '__main__':
    audit()
