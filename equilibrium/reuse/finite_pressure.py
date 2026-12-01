"""Test the impossible records at positive retained permeabilities with exact fractions."""
import csv
from fractions import Fraction as F
from math import floor
import sys

from absolute import PATH, records, shares
from compromise_verify import POINT, Q, UNIT, WEIGHT
from local import COLS
from pressure_gap import read

LIMIT = 652200000
BETAS = (F(1, 2), F(3, 4), F(9, 10), F(99, 100), F(999, 1000), F(1))


def lower_bound(beta, row, affine, half, proposal):
    joint = proposal['joint']
    # A feasible capped weight supports an ordered mean, for any strength.
    g = [F(0) for _ in range(33)]
    subtract = F(0)
    for k, p, z in joint['mixture']:
        assert max(z) <= WEIGHT and min(z) >= 0 and sum(z) == k * WEIGHT
        weight = F(p, WEIGHT)
        for j, w in enumerate(z):
            g[j] += weight * F(w, k * WEIGHT)
        choices = [affine['joint'], half['joint'], joint, affine['individual'][k-1], half['individual'][k-1]]
        feasible = []
        for choice in choices:
            y = sorted(shares(row, choice['x']), reverse=True)[:k]
            feasible.append(sum(beta * v / (1 - beta * v) for v in y) / k)
        subtract += weight * min(feasible)
    assert sum(g) == 1 and min(g) >= 0
    # Directly differentiate beta*x/(1-beta*x), using rational arithmetic with
    # no integer rounding of individual slopes or intercepts.
    t = [F(n, POINT) for n in joint['t']]
    price = [w * beta / (1 - beta * x)**2 for w, x in zip(g, t, strict=True)]
    intercept = -sum(w * (beta * x / (1 - beta * x))**2 for w, x in zip(g, t, strict=True))
    fixed = sum(F(b, Q) * v for b, v in zip(row['background'], price, strict=True))
    regional = sum(F(q, Q) * min(price[c] + price[c+1] for c in cols)
                   for q, cols in zip(row['mass'], COLS, strict=True))
    return max(0, floor(UNIT * (intercept + fixed + regional - subtract)))


def main():
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['source', 'index', *[f'lower_at_{b}' for b in BETAS]])
    for item, result in zip(records(), read(PATH.name), strict=True):
        name, i, row, half, _, affine = item
        assert (name, i) == (result['rock'], result['index'])
        if result['optimum_lower'] <= LIMIT:
            continue
        values = [lower_bound(b, row, affine, half, result['proposal']) for b in BETAS]
        assert values[-1] >= result['optimum_lower']
        out.writerow([name, i, *values])


if __name__ == '__main__':
    main()
