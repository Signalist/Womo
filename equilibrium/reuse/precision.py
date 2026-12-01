"""Reprice the two cases the worst-case rounding allowance cannot classify."""
import csv
from fractions import Fraction as F
from math import floor
import sys

from absolute import PATH, records, tail_costs
from compromise_verify import ALLOCATION, UNIT, WEIGHT, weights
from continuum import ceil_units, concave_slopes
from finite_pressure import LIMIT
from fixed_geometry import Independent, N, Plenum, materials, nominal_field, release
from local import COLS, support
from pressure_gap import read


def transport(row, masses, background, x):
    y = background.copy()
    offset = 0
    for q, mass, cols in zip(row['mass'], masses, COLS, strict=True):
        segment = x[offset:offset + len(cols)]
        assert min(segment) >= 0 and sum(segment) == q * ALLOCATION
        for j, w in zip(cols, segment, strict=True):
            share = F(w, q * ALLOCATION) if q else int(j == cols[0])
            y[j] += mass * share
            y[j+1] += mass * share
        offset += len(cols)
    assert offset == len(x)
    return tail_costs(y)


def reprice(row, affine, half, selected, field):
    raw = list(map(F.from_float, release(field)))
    norm = sum(raw)
    assert abs(norm-1) < F(1, 10**8) and min(raw) >= 0
    values = [x / norm for x in raw]
    masses, background = values[:-33], values[-33:]
    prefix = [support(masses, background, weights(c['z'], k)) / WEIGHT
              for k, c in enumerate(affine['individual'], 1)]
    floor_cost = tail_costs(concave_slopes(prefix))
    def costs(x):
        return transport(row, masses, background, x)
    old, new = costs(affine['joint']['x']), costs(selected['x'])
    alt = [min(a, b, costs(c['x'])[k], costs(h['x'])[k])
           for k, (a, b, c, h) in enumerate(zip(old, new, affine['individual'], half['individual'], strict=True))]
    assert all(a <= b for a, b in zip(floor_cost, alt, strict=True))
    return (floor(UNIT * max(a-b for a, b in zip(old, alt, strict=True))),
            ceil_units(max(a-b for a, b in zip(old, floor_cost, strict=True))),
            ceil_units(max(a-b for a, b in zip(new, floor_cost, strict=True)))), values


def main():
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['source', 'index', 'assembly', 'linear_lo', 'linear_hi', 'selected_hi', 'release_l1_between_assemblies'])
    engines = [('head', Independent(N)), ('flux', Plenum())]
    cases = []
    for entry, mat, result in zip(records(), materials(), read(PATH.name), strict=True):
        name, i, row, half, _, affine = entry
        assert (name, i) == mat[:2] == (result['rock'], result['index'])
        eps = result['rounding_allowance']
        if result['bounds']['selected'][1] + eps <= LIMIT or result['optimum_lower'] - eps > LIMIT:
            continue
        assert result['selection'] == 'endpoint'
        cases.append((name, i))
        results = []
        for label, engine in engines:
            _, field = nominal_field(engine, mat[-1])
            prices, masses = reprice(row, affine, half, result['proposal']['joint'], field)
            results.append((label, prices, masses))
        difference = sum(abs(x-y) for x, y in zip(results[0][2], results[1][2], strict=True))
        for label, prices, _ in results:
            out.writerow([name, i, label, *prices, float(difference)])
    assert cases == [('S2', 0), ('Upper Ness', 74)]


if __name__ == '__main__':
    main()
