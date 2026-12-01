"""One scalar read in a tapered Darcy region, with verified absolute pressure regret."""
from fractions import Fraction as F
from math import floor

import numpy as np

from absolute import lower_optimum, shares, tail_costs
from compromise import Program
from compromise_verify import ALLOCATION, Q, UNIT, WEIGHT, allocation, ceil_div, weights
from continuum import ceil_units, concave_slopes
from finite_pressure import LIMIT
from local import COLS, M, loads, support
from taper import GROUP, TOP, integer_vector, release

ACTIVE = list(map(int, np.unique(GROUP[TOP.ravel()])))
MENU = [(g, c) for g in ACTIVE for c in (COLS[g] if len(COLS[g]) > 2 else COLS[g][:1])]
assert len(MENU) == 62


def state(field):
    field = field / field.sum()
    sums = release(field)
    digital = integer_vector(sums, Q)
    return dict(mass=digital[:-M].tolist(), background=digital[-M:].tolist(),
                rounding_l1=float(np.abs(digital/Q - sums).sum()))


def observe(field, row, query):
    g, c = query
    region = TOP & (GROUP.reshape(field.shape) == g)
    total = field[region].sum()
    fraction = field[:, c][region[:, c]].sum() / total if total else 0.
    return int(np.floor(row['mass'][g] * fraction + .5))


def condition(row, query, value):
    g, c = query
    mass = list(row['mass'])
    background = list(row['background'])
    columns = COLS.copy()
    assert c in columns[g] and 0 <= value <= mass[g]
    columns[g] = tuple(j for j in columns[g] if j != c)
    assert columns[g]
    mass[g] -= value
    background[c] += value
    background[c+1] += value
    return dict(mass=mass, background=background, columns=columns,
                rounding_l1=row['rounding_l1'] + 1/Q)


def transport(x, query, remainder):
    g, c = query
    start = sum(map(len, COLS[:g]))
    stop = start + len(COLS[g])
    left = [v for j, v in zip(COLS[g], x[start:stop], strict=True) if j != c]
    if not sum(left):
        left = [1] * len(left)
    den = sum(left)
    pairs = [divmod(w * remainder * ALLOCATION, den) for w in left]
    nums = [n for n, _ in pairs]
    for j in sorted(range(len(nums)), key=lambda j: -pairs[j][1])[:remainder * ALLOCATION - sum(nums)]:
        nums[j] += 1
    return x[:start] + nums + x[stop:]


def prefix_profile(row, individual):
    columns = row.get('columns', COLS)
    prefix = [F(support(row['mass'], row['background'], weights(s['z'], k), columns), WEIGHT*Q)
              for k, s in enumerate(individual, 1)]
    return tail_costs(concave_slopes(prefix))


def fresh(row, anchor=None):
    p = Program(row)
    individual = []
    for k in range(1, M+1):
        term, _ = p.solve(np.array([k]), None, 0, affine=True)
        individual.append(dict(x=term['x'], z=term['z']))
    profile = prefix_profile(row, individual)
    joint, _ = p.solve(np.arange(1, M+1), np.asarray(profile, dtype=float), 12, anchor,
                       inverse_contrast=1)
    return dict(individual=individual, joint=joint)


def price(row, cert, query=None):
    # An old dual remains feasible after conditioning. Primal allocations
    # have to move to the returned section of the regional simplex.
    columns = row.get('columns', COLS)
    def feasible(x):
        return x if query is None else transport(x, query, row['mass'][query[0]])
    def upper(x, k):
        nums = sorted(loads(row['mass'], row['background'], allocation(feasible(x)), columns), reverse=True)
        den = Q * ALLOCATION
        assert nums[0] < den
        return F(ceil_div(sum(ceil_div(UNIT*n, den-n) for n in nums[:k]), k), UNIT)
    individual, joint = cert['individual'], cert['joint']
    profile = prefix_profile(row, individual)
    y = shares(row, feasible(joint['x']))
    cost = tail_costs(y)
    cap = ceil_units(max(a-b for a, b in zip(cost, profile, strict=True)))
    competitors = [F(0)] * M
    for k, _, _ in joint['mixture']:
        competitors[k-1] = min(cost[k-1], upper(individual[k-1]['x'], k))
    lower = lower_optimum(row, joint, competitors)
    assert 0 <= lower <= cap
    return [lower, cap], y


def evaluate(row, parent, query, value, stored=None):
    sub = condition(row, query, value)
    bracket, anchor = price(sub, parent, query)
    refined = None
    if bracket[0] <= LIMIT < bracket[1]:
        refined = fresh(sub, np.asarray(anchor, dtype=float)) if stored is None else stored
        other, _ = price(sub, refined)
        bracket = [max(bracket[0], other[0]), min(bracket[1], other[1])]
    assert bracket[0] <= bracket[1]
    return dict(value=value, bounds=bracket, refined=refined)


def policies(row, joint):
    # For one fixed mixture, the unavoidable disagreement is the difference
    # between buying a common cheapest coordinate and separate cheapest ones.
    from compromise_verify import POINT
    slopes = [F(POINT**2, (POINT-t)**2) for t in joint['t']]
    mixture = []
    for k, p, z in joint['mixture']:
        prices = [F(w, k*WEIGHT)*s for w, s in zip(weights(z,k), slopes, strict=True)]
        mixture.append((F(p, WEIGHT), [a+b for a,b in zip(prices, prices[1:])]))
    def disagreement(cols):
        shared = min(sum(p*v[c] for p,v in mixture) for c in cols)
        return shared - sum(p*min(v[c] for c in cols) for p,v in mixture)
    scores = []
    base = {g:disagreement(COLS[g]) for g in ACTIVE}
    for g, c in MENU:
        rest = tuple(i for i in COLS[g] if i != c)
        scores.append(row['mass'][g] * (base[g] - disagreement(rest)))
    priced = max(range(len(MENU)), key=lambda i:(scores[i], row['mass'][MENU[i][0]], -i))
    largest = max(ACTIVE, key=lambda g: row['mass'][g])
    return dict(priced=priced, largest=MENU.index((largest, COLS[largest][0])))


def label(bounds):
    lo, hi = bounds
    return 'pass' if hi <= LIMIT else ('fail' if lo > LIMIT else 'unresolved')


def physical_label(row, bounds):
    columns = row.get('columns', COLS)
    peak = max(b + sum(q for q, cols in zip(row['mass'], columns, strict=True)
                       if j in cols or j-1 in cols) for j,b in enumerate(row['background']))
    eps = F.from_float(row['rounding_l1']) + F(2, 10**8)
    gap = 1 - F(peak, Q) - eps
    if gap <= 0:
        return 'unresolved'
    allowance = ceil_units(2*eps/gap**2)
    return label((bounds[0]-allowance, bounds[1]+allowance))
