"""One endpoint program and rational certificates for absolute all-strength pressure regret."""
import argparse
import csv
from fractions import Fraction as F
import gzip
from itertools import accumulate
import json
from math import floor
import sys
from time import perf_counter, process_time

import numpy as np

from compromise import Program
from compromise_verify import M, NESTED, Q, UNIT, WEIGHT, allocation, tangent_minimum, weights
from continuum import ceil_units, profiles
from local import COLS, loads, validate
from pressure_gap import HERE, panels, read

PATH = HERE / 'absolute.json.gz'
METHODS = ('linear', 'half', 'selected')


def tail_costs(hit):
    values = sorted(hit, reverse=True)
    assert 0 <= values[-1] <= values[0] < 1
    return [s / k for k, s in enumerate(accumulate(v / (1 - v) for v in values), 1)]


def shares(row, x):
    a = allocation(x)
    return [F(v, Q * a['denominator']) for v in loads(row['mass'], row['background'], a, row.get('columns', COLS))]


def rounding_allowance(row):
    # Couple any two archives by keeping the same within-region proportions.
    # Every hit share then differs by at most the L1 perturbation in released masses.
    peak_mass = max(b + sum(q for q, cols in zip(row['mass'], COLS, strict=True)
                            if j in cols or j - 1 in cols)
                    for j, b in enumerate(row['background']))
    # The two nominal assemblies have positive masses of total 1 to within
    # 1e-8. Allow 2e-8 for normalizing the raw release and arithmetic.
    eps = F.from_float(row['rounding_l1']) + F(2, 10**8)
    peak = F(peak_mass, Q) + eps
    assert peak < 1
    return ceil_units(2 * eps / (1 - peak)**2)


def records():
    affines = {(v['rock'], v['i']): v for v in read('compromise-affine.json.gz')['rows']}
    for rock, i, row, half, profile, _, _ in panels():
        yield rock, i, row, half, profile, row['affine'] if 'layer' in row else affines[rock, i]


def lower_optimum(row, joint, individual_upper):
    # A convex combination of ordered-mean support planes lower-bounds their maximum.
    combo = [0] * M
    sub = F(0)
    probs = {}
    for k, p, z in joint['mixture']:
        assert 1 <= k <= M and k not in probs and 0 < p <= WEIGHT
        probs[k] = p
        sub += F(p, WEIGHT) * individual_upper[k-1]
        for j, w in enumerate(weights(z, k)):
            combo[j] += (NESTED // k) * p * w
    assert sum(probs.values()) == WEIGHT
    plane = tangent_minimum(row['mass'], row['background'], combo, joint['t'], inverse_contrast=1,
                            columns=row.get('columns', COLS))
    return max(0, floor(plane - UNIT * sub))


def price(row, half, profile, affine, proposal):
    if affine['type'] == 'common':
        assert half['type'] == 'common' and validate(row['mass'], row['background'], row['arms']['full'])
        assert profile['raw_upper'] == 0 and proposal is None
        return dict(bounds={m: [0, 0] for m in METHODS}, optimum_lower=0, selection='common')
    floor_cost = tail_costs(map(F, profile['lower_profile']))
    old = tail_costs(shares(row, affine['joint']['x']))
    assert old == tail_costs(map(F, profile['load']))
    half_cost = tail_costs(shares(row, half['joint']['x']))
    candidate = old if 'reason' in proposal else tail_costs(shares(row, proposal['joint']['x']))
    def cap(cost):
        return max(a - b for a, b in zip(cost, floor_cost, strict=True))
    improve = cap(candidate) < cap(old)
    selected = candidate if improve else old
    # These fixed-strength feasible competitors serve as lower-bound evidence only.
    upper = []
    for k, (a, h) in enumerate(zip(affine['individual'], half['individual'], strict=True)):
        upper.append(min(old[k], half_cost[k], candidate[k], tail_costs(shares(row, a['x']))[k],
                         tail_costs(shares(row, h['x']))[k]))
    assert all(l <= u for l, u in zip(floor_cost, upper, strict=True))
    bounds = {}
    for label, cost in zip(METHODS, (old, half_cost, selected), strict=True):
        lower = max(F(0), max(x - u for x, u in zip(cost, upper, strict=True)))
        bounds[label] = [floor(lower * UNIT), ceil_units(cap(cost))]
    lower = 0 if 'reason' in proposal else lower_optimum(row, proposal['joint'], upper)
    assert all(0 <= lo <= hi and lower <= hi for lo, hi in bounds.values())
    assert bounds['selected'][1] <= bounds['linear'][1] == profile['caps']['1']['profile']
    return dict(bounds=bounds, optimum_lower=lower, selection='endpoint' if improve else 'linear')


def run(verify):
    original = read(PATH.name) if verify else []
    if verify:
        assert len(original) == 229
    start, wall = process_time(), perf_counter()
    outputs = []
    calls = 0
    for index, (rock, i, row, half, profile, affine) in enumerate(records()):
        joint = None
        if verify:
            joint = original[index]['proposal']
            y, v = profiles(row, affine)
            assert y == list(map(F, profile['load'])) and v == list(map(F, profile['lower_profile']))
        elif affine['type'] != 'common':
            try:
                if process_time() - start >= 240:
                    raise RuntimeError('CPU cap')
                program = Program(row)
                assert program.hi.max() < 1
                targets = np.asarray(tail_costs(map(F, profile['lower_profile'])), dtype=float)
                anchor = np.asarray(shares(row, affine['joint']['x']), dtype=float)
                calls += 1
                proposal, _ = program.solve(np.arange(1, M+1), targets, 12, anchor, inverse_contrast=1)
                joint = dict(joint=proposal)
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                joint = dict(reason=str(exc))
        result = dict(rock=rock, index=i, proposal=joint, rounding_allowance=rounding_allowance(row),
                      **price(row, half, profile, affine, joint))
        if verify:
            assert original[index] == result
        outputs.append(result)
    assert calls <= 229 and len(outputs) == 229
    if not verify:
        PATH.write_bytes(gzip.compress(json.dumps(outputs, separators=(',', ':')).encode(), mtime=0))
    print(f'{len(outputs)} records, {calls} LPs, {process_time()-start:.3f} CPU s, {perf_counter()-wall:.3f} wall s')


def summary():
    writer = csv.writer(sys.stdout, lineterminator='\n')
    fields = [f'{m}_{end}' for m in METHODS for end in ('lo', 'hi')]
    writer.writerow(['source', 'index', 'selection', 'optimum_lower', 'rounding_allowance', *fields])
    for item in read(PATH.name):
        writer.writerow([item['rock'], item['index'], item['selection'], item['optimum_lower'], item['rounding_allowance'],
                         *[v for m in METHODS for v in item['bounds'][m]]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('run', 'verify', 'summary'))
    mode = parser.parse_args().mode
    if mode == 'summary':
        summary()
    else:
        run(mode == 'verify')
