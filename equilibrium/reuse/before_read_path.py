"""All-reply exact reuse on a three-edge path, verified by rational prefix minimization."""
import csv
from fractions import Fraction as F
from itertools import accumulate, combinations, product
import sys


def clipped(x, upper):
    return max(F(0), min(upper, x))


def crossings(x0, x1, y0, y1):
    if y0 * y1 < 0:
        return [x0 - y0 * (x1 - x0) / (y1 - y0)]
    return []


def balance_points(b, q, s):
    remaining = q - s
    left, right = (b[0], b[1] + s), (b[2] + s, b[3])
    return [(remaining + f(right) - f(left)) / 2 for f in (max, min)]


def middle_intervals(b, q):
    # Only the two order switches and the clipping boundaries can change a slope.
    primary = sorted({F(0), q, clipped(b[0]-b[1], q), clipped(b[3]-b[2], q)})
    knots = set(primary)
    for a, d in zip(primary, primary[1:]):
        for left, right in zip(balance_points(b, q, a), balance_points(b, q, d), strict=True):
            knots.update(crossings(a, d, left, right))
            knots.update(crossings(a, d, left-(q-a), right-(q-d)))
    return sorted(knots)


def common(b, q, location, s):
    if location != 1:
        return True
    high, low = balance_points(b, q, s)
    return clipped(high, q-s) == clipped(low, q-s)


def prefix_oracle(b, q, location, s):
    # Each sorted prefix is a convex polygonal function of the residual split.
    available = [c for c in range(3) if c != location]
    def loads(x):
        result = list(b)
        for edge, mass in zip([location, *available], [s, x, q-s-x], strict=True):
            result[edge] += mass
            result[edge+1] += mass
        return result
    a, d = F(0), q-s
    lo, hi = loads(a), loads(d)
    knots = {a, d}
    for i, j in combinations(range(4), 2):
        knots.update(crossings(a, d, lo[i]-lo[j], hi[i]-hi[j]))
    prefixes = [tuple(accumulate(sorted(loads(x), reverse=True))) for x in knots]
    return tuple(map(min, zip(*prefixes))) in prefixes


def interior_bound():
    # s=1/4, x on the left residual edge. Split the interval at 15/64.
    def h(beta, t):
        return 1 / (1 - beta*t)
    first = h(1,F(33,64)) - h(1,F(1,2))
    beta = F(1,4)
    third = (2*h(beta,F(31,64)) + h(beta,F(1,2))
             - h(beta,F(3,4)) - 2*h(beta,F(1,4))) / 3
    assert min(first,third) > F(6522,10**7)
    return min(first,third)


def main():
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['background','location','integer_replies_with_common_witness',
                     'all_real_replies_have_common_witness','first_failing_probe'])
    q = F(4)
    checks = 0
    for base in product(range(5),repeat=4):
        if sum(base) != 4:
            continue
        b = list(map(F, base))
        for loc in range(3):
            knots = middle_intervals(b,q) if loc == 1 else [F(0),q]
            points = sorted(set(knots) | set(map(F,range(5))) |
                            {(a+d)/2 for a,d in zip(knots,knots[1:])})
            for s in points:
                assert common(b,q,loc,s) == prefix_oracle(b,q,loc,s)
            checks += len(points)
            fails = [s for s in knots if not common(b,q,loc,s)]
            writer.writerow([' '.join(map(str,base)),loc,sum(common(b,q,loc,F(s)) for s in range(5)),
                             int(not fails),str(fails[0]) if fails else ''])
    b = [F(2), F(0), F(2), F(0)]
    assert all(common(b,q,1,s) for s in (F(0),q))
    assert not common(b,q,1,q/2)
    print(f'{checks} independent prefix-oracle checks; interior pressure lower {interior_bound()}', file=sys.stderr)


if __name__ == '__main__':
    main()
