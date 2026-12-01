"""Check certificate and acceptance rankings on the same five-probe menu."""
import csv
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from pathlib import Path

from regional_feed_resistance import (FOOTPRINTS, Q, R, TARGET, balance, crossover, direct_pressures,
                                      excludes, invert, loss, witnesses)

P = F(1, 3)
NAMES = ('a', 'b', 'c', 'x', 'y')


def sharp_range(q, read, t):
    r = 1 - q
    if read == 0:
        return max(q-t, t, P), max(q, 1-t)
    if read == 1:
        return max((q+t)/2, P), max(q, 1-t)
    if read == 2:
        return max(q-t, t, (r+t)/2), max(q, t+r)
    x = t if read == 3 else r-t
    return max((q+x)/2, r-x), q+x


def rates(q, h):
    r = 1 - q
    if not P <= h < 1:
        return (F(0),) * 5
    if h >= q:
        z = (1-h)/q
        x = (1-h)/r
        return 2*z-z*z, 2*z-z*z, z*z, x, x
    length = (2*h-q)/q
    a, b = length, 2*length-length*length
    c = (3*h-1)*(1-h)/(q*q) if h < r else a
    x = (min(r, 2*h-q)-max(0, r-h))/r
    return a, b, c, x, x


def raw_range(q, index, value):
    """Optimize the original piecewise linear mask maximum over its planar cells."""
    r = 1 - q
    state = [F(0)] * 5
    state[index] = value
    u = [0] * 5
    v = [0] * 5
    if index < 3:
        first, second = [j for j in range(3) if j != index]
        available = q-value
        state[second], state[4] = available, r
        u[first], u[second], v[3], v[4] = 1, -1, 1, -1
        boundaries = ((1, 0, 0), (1, 0, available), (0, 1, 0), (0, 1, r))
        feasible = lambda x, y: 0 <= x <= available and 0 <= y <= r
    else:
        state[2], state[7-index] = q, r-value
        u[0], u[2], v[1], v[2] = 1, -1, 1, -1
        boundaries = ((1, 0, 0), (0, 1, 0), (1, 1, q))
        feasible = lambda x, y: x >= 0 and y >= 0 and x+y <= q
    lines = {tuple(sum(z for z, keep in zip(vec, mask, strict=True) if keep)
                   for vec in (u, v, state)) for mask in FOOTPRINTS}
    crossings = {(a-d, b-e, f-c) for (a, b, c), (d, e, f) in combinations(lines, 2)}
    candidates = set()
    for (a, b, c), (d, e, f) in combinations(set(boundaries) | crossings, 2):
        det = a*e-b*d
        if det:
            point = (F(c*e-b*f, det), F(a*f-c*d, det))
            if feasible(*point):
                candidates.add(point)
    values = [max(a*x+b*y+c for a, b, c in lines) for x, y in candidates]
    return min(values), max(values)


def integrated_rates(q, h):
    """Integrate using the conditional ranges instead of the derived probability formulas."""
    r = 1-q
    knots = (q-h, h, 2*h-q, 2*h-r, h-r, 1-h)
    remote_knots = (r-h, 2*h-q, h-q)
    result = []
    for index in range(5):
        end = q if index < 3 else r
        breaks = knots if index < 3 else remote_knots if index == 3 else tuple(r-t for t in remote_knots)
        cuts = sorted({F(0), end} | {t for t in breaks if 0 <= t <= end})
        mass = F(0)
        for a, b in zip(cuts, cuts[1:]):
            lower, upper = sharp_range(q, index, (a+b)/2)
            if lower <= h < upper:
                mass += (b-a)*(2*q-a-b)/(q*q) if index < 3 else (b-a)/r
        result.append(mass)
    return tuple(result)


def verify_plain():
    for q in (F(51,100), F(21,40), F(11,20), F(3,5), F(13,20)):
        r = 1-q
        crossover = 1-q*q/r
        thresholds = {F(j,48) for j in range(49)} | {P, r, F(1,2), q, F(1)}
        if P < crossover < r:
            thresholds.add(crossover)
        for read in range(5):
            end = q if read < 3 else r
            for value in {end*i/16 for i in range(17)} | ({q-P, P, r} if read < 3 else {r-P}):
                assert sharp_range(q, read, value) == raw_range(q, read, value)
                if read >= 3:
                    x = value if read == 3 else r-value
                    c = (q-x)/2
                    state = (q-c, 0, c, x, r-x)
                    peak = max(sum(z for z, m in zip(state, mask, strict=True) if m) for mask in FOOTPRINTS)
                    assert peak == sharp_range(q, read, value)[0]
        for h in thresholds:
            values = rates(q, h)
            assert values == integrated_rates(q, h)
            assert min(values) == min(values[2], values[3])
            if P < h < 1:
                predicted = 3 if h < crossover else 2
                assert values[predicted] == min(values)
    values = rates(Q, F(2,3))
    assert values == (F(65,81), F(65,81), F(25,81), F(5,6), F(5,6))
    assert values[3]-values[2] == F(85,162)
    assert min(values[0],values[3])-values[2] == F(40,81)
    return values


def verify_feeds():
    cap = P
    levels = (F(0), F(1,10), F(1,5), F(3,10), F(39,100))
    for local, remote in product(levels, repeat=2):
        max_local, max_remote = loss(Q, Q, local), loss(R, R, remote)
        assert max(max_local,max_remote) <= cap < max_local+max_remote
        c_edge = invert(cap-max_remote, Q, local)
        x_edge = invert(cap-max_local, R, remote)
        missing_local = 1-c_edge/Q
        a, c, x = 2*missing_local-missing_local**2, missing_local**2, 1-x_edge/R
        assert c < min(a, x)
        yield local, remote, a, a, c, x, x, min(a, x)-c



def finite_boundary_upper():
    """Certify that the acceptance-optimal read meets finite certificate tolerance."""
    feeds = F(0), F(39, 100)
    saturation = invert(loss(R, R, feeds[1]), Q, feeds[0])
    tolerance = F(649, 10**6)

    @cache
    def candidate(c):
        x = F(1009, 200000)*(Q-c)
        return max(direct_pressures((Q-c, 0, c, x, R-x), feeds))

    @cache
    def balance_lower(c):
        hit = loss(c, Q, feeds[0])
        if c >= saturation:
            return hit
        x = balance(c, feeds)
        return min(hit + loss(x, R, feeds[1]), loss(R-x, R, feeds[1]))

    todo = [(F(0), saturation, 0), (saturation, Q, 0)]
    certified = 0
    while todo:
        left, right, depth = todo.pop()
        lower_hit = max(loss(Q-right, Q, feeds[0]), balance_lower(left))
        upper_excess = max(candidate(left), candidate(right)) - 1/(1-lower_hit)
        if upper_excess <= tolerance:
            certified += 1
        else:
            assert depth < 24
            middle = (left+right)/2
            todo.extend(((left,middle,depth+1), (middle,right,depth+1)))
    return tolerance, certified


def finite_fallback_gap(row):
    feeds = row[:2]
    split = crossover(feeds)
    read, replies, upper = list(witnesses(feeds, split, balance(split, feeds)))[2]
    outside = excludes(read, replies, upper, feeds, TARGET)
    assert outside == (feeds != (F(0), F(39,100)))
    return row[-1] if outside else F(0)


def verify_uniform_feed_bound():
    largest_feed = F(39, 100)
    smallest_local = loss(Q, Q, largest_feed)
    smallest_remote = loss(R, R, largest_feed)
    assert smallest_local + smallest_remote > P
    a_min = 1 - invert(P-smallest_remote, Q, largest_feed)/Q
    b_min = 1 - invert(P-smallest_local, R, largest_feed)/R
    assert a_min >= F(1, 6) and F(5, 8)*b_min > F(4, 25)
    assert F(1, 5)/(4*(P-F(1, 5))) == F(3, 8)


def main():
    simple = verify_plain()
    verify_uniform_feed_bound()
    feed_rows = list(verify_feeds())
    output = Path(__file__).with_name('regional-read-objectives.csv')
    with output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('local_feed_fraction','remote_feed_fraction', *NAMES, 'local_only_zero_excess_gap',
                         'local_only_at_0_06522_pct_gap'))
        writer.writerows([*row, finite_fallback_gap(row)] for row in feed_rows)
    upper, cells = finite_boundary_upper()
    print(f'Finite-tolerance exception certified over {cells} intervals at {100*float(upper):.4f}% excess.')
    print('Original-mask optima, conditional rates and ranking transitions checked at five masses.')
    print('All-probe fallback rates at 1.5 times nominal pressure:', ', '.join(map(str, simple)))
    print('Local-only gap range across 25 feed settings:',
          f'{100*float(min(row[-1] for row in feed_rows)):.6f} to',
          f'{100*float(max(row[-1] for row in feed_rows)):.6f} percentage points.')


if __name__ == '__main__':
    main()
