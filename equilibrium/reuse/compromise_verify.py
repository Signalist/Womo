"""Integer-only bounds for half-strength tail regret, independent of the LP formulation."""
import gzip
import json
from math import lcm
from pathlib import Path

from local import COLS, M, Q, loads

HERE = Path(__file__).resolve().parent
UNIT = 10**12
WEIGHT = 2**25
POINT = 2**26
ALLOCATION = 2**22
NESTED = lcm(*range(1, M+1))


def ceil_div(n, d):
    return -(-n//d)


def risk_intervals(mass, b, allocation):
    den = allocation['denominator']*Q
    y = sorted(loads(mass, b, allocation), reverse=True)
    assert len(y) == M and 0 <= y[-1] <= y[0] <= den
    low, high = [], []
    low_prefix = high_prefix = 0
    for k, v in enumerate(y, 1):
        # Work with h(y)-1 = y/(2-y) to improve the LP's numerical scaling.
        low_prefix += UNIT*v//(2*den-v)
        high_prefix += ceil_div(UNIT*v, 2*den-v)
        low.append(low_prefix//k)
        high.append(ceil_div(high_prefix, k))
    return low, high


def weights(z, k):
    assert len(z) == M and min(z) >= 0 and max(z) <= WEIGHT and sum(z) == k*WEIGHT
    return z


def tangent_minimum(mass, b, mixture, points, *, inverse_contrast=2, columns=COLS):
    assert len(points) == len(mixture) == M and min(mixture) >= 0 and sum(mixture) > 0
    offset = total = 0
    prices = []
    for t, w, known in zip(points, mixture, b, strict=True):
        assert 0 <= t <= POINT
        assert t < inverse_contrast*POINT
        square = (inverse_contrast*POINT-t)**2
        intercept = -ceil_div(UNIT*t*t, square)
        slope = inverse_contrast*UNIT*POINT**2//square
        price = w*slope
        offset += w*intercept
        total += price*known
        prices.append(price)
    for q, cols in zip(mass, columns, strict=True):
        total += q*min(prices[j]+prices[j+1] for j in cols)
    return (offset*Q+total)//(Q*sum(mixture))


def allocation(nums):
    return dict(denominator=ALLOCATION, numerators=nums)


def individual_bounds(mass, b, k, cert):
    upper = risk_intervals(mass, b, allocation(cert['x']))[1][k-1]
    lower = max(0, tangent_minimum(mass, b, weights(cert['z'], k), cert['t']))
    assert lower <= upper
    return lower, upper


def bound_record(row, record):
    mass, b = row['mass'], row['background']
    if record['type'] == 'common':
        common = row['arms']['full']['allocation']
        den = common['denominator']
        y = loads(mass, b, common)
        for v in set(y):
            subset = {j for j, yj in enumerate(y) if yj >= v}
            minimum = sum(b[j] for j in subset)
            minimum += sum(q*min(int(c in subset)+int(c+1 in subset) for c in cols)
                           for q, cols in zip(mass, COLS, strict=True))
            assert den*minimum == sum(y[j] for j in subset)
        low, high = risk_intervals(mass, b, common)
        return [0, 0], list(map(list, zip(low, high)))
    if record['type'] == 'fallback':
        # f_k >= 0 and the archived allocation is feasible, even if the LP failed.
        high = risk_intervals(mass, b, row['arms']['full']['allocation'])[1]
        return [0, max(high)], [[0, u] for u in high]
    assert record['type'] == 'optimized' and len(record['individual']) == M
    bounds = [individual_bounds(mass, b, k, cert) for k, cert in enumerate(record['individual'], 1)]
    joint = record['joint']
    upper_scores = risk_intervals(mass, b, allocation(joint['x']))[1]
    upper = max(v-a for v, (a, _) in zip(upper_scores, bounds, strict=True))
    combined = [0]*M
    subtract = used = 0
    ids = set()
    for k, prob, z in joint['mixture']:
        assert 1 <= k <= M and k not in ids and 0 < prob <= WEIGHT
        ids.add(k)
        used += prob
        subtract += prob*bounds[k-1][1]
        for j, w in enumerate(weights(z, k)):
            combined[j] += (NESTED//k)*prob*w
    assert used == WEIGHT
    lower = max(0, tangent_minimum(mass, b, combined, joint['t'])-ceil_div(subtract, WEIGHT))
    assert 0 <= lower <= upper
    return [lower, upper], list(map(list, bounds))


def verify():
    rows = json.loads((HERE/'taper.json').read_text())['rows']
    with gzip.open(HERE/'compromise.json.gz', 'rt') as stream:
        result = json.load(stream)
    assert len(rows) == 144 and len({(r['rock'],r['i']) for r in rows}) == 144
    for row, record in zip(rows, result['rows'], strict=True):
        assert (record['rock'], record['i']) == (row['rock'], row['i'])
        bounds, tails = bound_record(row, record)
        assert bounds == record['bounds'] and tails == record['tail_bounds']
        assert record['resolved'] == (bounds[1]-bounds[0] <= UNIT//10**6)
    print('Verified 144 optimal compromise brackets and 4752 individual tail brackets without an LP.')


if __name__ == '__main__':
    verify()
