"""Bracket the exact best affine pressure loss and check the reversed read on parallel branches."""
import csv
from fractions import Fraction as F
from math import ceil, floor
from time import process_time

from pressure_gap import HERE, UNIT


def branch_pressures(m, beta, t, x):
    branches = [(0, m*t), (1, x), (2, m*(1-t)), (4, 1-m-x)]
    assert min(mass for _, mass in branches) >= 0
    return sorted((1/sum(mass*(1-beta if j in (c,c+1) else 1)
                         for c, mass in branches) for j in range(6)), reverse=True)


def bounds(m, beta):
    r = 1-m
    def phi(h):
        return 1/(1-beta*h)
    left, right = (r-m)/2, (r-m/2)/2
    for _ in range(52):
        x = (left+right)/2
        end = phi(m+x)-phi((r+m)/2)
        middle = phi(r-x)-phi((r+m/2)/2)
        if end > middle:
            right = x
        else:
            left = x
    return x, floor(UNIT*min(end, middle)), ceil(UNIT*max(end, middle))


def feasible_interval(m, beta, t, excess):
    """Invert all six branch pressure constraints for a fixed reply."""
    r = 1-m
    x_opt = (r-m*max(t, 1-t))/2
    max_pressure = branch_pressures(m, beta, t, x_opt)[0]+excess
    lower, upper = F(0), r
    for j in range(6):
        def conductance(x):
            shares = (m*t, x, m*(1-t), r-x)
            return sum(w*(1-beta if j in (c,c+1) else 1)
                       for c,w in zip((0,1,2,4), shares, strict=True))
        left, right = conductance(0), conductance(r)
        target = 1/max_pressure
        if left == right:
            assert left >= target
        elif right > left:
            lower = max(lower, r*(target-left)/(right-left))
        else:
            upper = min(upper, r*(target-left)/(right-left))
    return lower, upper


def physical_widths(m, beta):
    """Verify attained bounds of actual pressures and the worst width of each read."""
    r = 1-m
    def phi(hit):
        return 1/(1-beta*hit)
    grid = [F(i,16) for i in range(17)]
    maxima = [F(0), F(0)]
    all_pressures = []
    for t in grid:
        a = m*max(t, 1-t)
        xs = [r*v for v in grid]+[(r-a)/2]
        visible_t = [branch_pressures(m,beta,t,x)[0] for x in xs]
        assert min(visible_t) == phi((r+a)/2) and max(visible_t) == phi(r+a)
        x = r*t
        visible_x = [branch_pressures(m,beta,v,x)[0] for v in grid]
        assert min(visible_x) == phi(max(m/2+x,r-x))
        assert max(visible_x) == phi(max(m+x,r-x))
        all_pressures.extend(visible_t+visible_x)
        maxima = [max(old, max(values)-min(values)) for old,values in
                  zip(maxima,(visible_t,visible_x),strict=True)]
    no_read = max(all_pressures)-min(all_pressures)
    assert no_read == phi(1)-phi((r+m/2)/2)
    assert maxima == [phi(1)-phi(F(1,2)), phi(1)-phi(1-m/2)]
    assert 0 < maxima[1] < maxima[0] < no_read
    return dict(no_read_width=str(no_read), original_width=str(maxima[0]),
                reversed_width=str(maxima[1]), full_read_width='0')


def threshold_ambiguity(m, beta):
    """Compare exact threshold decisions under independent uniform splits."""
    r = 1-m
    first_hit = (r+m/2)/2
    knots = {F(0), first_hit, F(1,2), 1-m/2, F(1)}
    tests = knots | {F(j,16) for j in range(17)}
    def phi(hit):
        return 1/(1-beta*hit)
    grid = [F(i,16) for i in range(17)]
    for h in sorted(tests):
        threshold = phi(h)
        a = max(m/2, min(m, 2*h-r))
        b = max(m/2, min(m, h-r))
        split_points = sorted({F(0), 1-a/m, a/m, 1-b/m, b/m, F(1)})
        read_points = sorted({max(F(0), min(r, x)) for x in (0,r,r-h,h-m/2,h-m)})
        ambiguity = [F(0), F(0)]
        for which, points in enumerate((split_points, read_points)):
            midpoints = [(u+v)/2 for u,v in zip(points,points[1:])]
            statuses = {}
            for q in sorted(set(points)|set(midpoints)):
                if which == 0:
                    hit = m*max(q,1-q)
                    choices = [r*x for x in grid]+[(r-hit)/2]
                    values = [branch_pressures(m,beta,q,x)[0] for x in choices]
                    ambiguous = (r+hit)/2 <= h < r+hit
                else:
                    values = [branch_pressures(m,beta,t,q)[0] for t in grid]
                    ambiguous = max(m/2+q,r-q) <= h < max(m+q,r-q)
                assert (min(values) <= threshold < max(values)) == ambiguous
                statuses[q] = ambiguous
            ambiguity[which] = sum((v-u for (u,v), q in
                                    zip(zip(points,points[1:]),midpoints,strict=True) if statuses[q]),
                                   F(0))
            if which == 1:
                ambiguity[which] /= r
        if h < first_hit or h == 1:
            expected = [F(0), F(0)]
        elif h < F(1,2):
            expected = [4*(h-first_hit)/m, 2*(h-first_hit)/r]
        else:
            expected = [min(F(1), 2*(1-h)/m), min(m/2,1-h)/r]
        assert ambiguity == expected
        # At the minimum, a single isolated reply is ambiguous despite zero probability.
        if first_hit <= h < 1:
            assert min(ambiguity) > 0 or h == first_hit
            if h == first_hit:
                split = (r-m/2)/2
                assert branch_pressures(m,beta,F(1,2),split)[0] == threshold
                assert branch_pressures(m,beta,F(1,2),r)[0] > threshold
                assert branch_pressures(m,beta,F(0),split)[0] > threshold
        if h == F(1,2):
            result = dict(reference_threshold=str(threshold),
                          expected_reads_original=str(1+ambiguity[0]),
                          expected_reads_reversed=str(1+ambiguity[1]))
    return result


def check(m, beta):
    r = 1-m
    x, lower, upper = bounds(m, beta)
    assert upper-lower <= 2
    for eps, feasible in [(F(lower, UNIT), False), (F(upper, UNIT), True)]:
        intervals = [feasible_interval(m, beta, t, eps) for t in (F(0), F(1,2), F(1))]
        (a,b), (c,d), (e,f) = intervals
        assert (a,b) == (e,f)
        assert (max(a,c) <= min(b,d)) == feasible
    grid = [F(i,16) for i in range(17)]
    for t in grid:
        opt = (r-m*max(t, 1-t))/2
        gap = branch_pressures(m,beta,t,x)[0]-branch_pressures(m,beta,t,opt)[0]
        assert 0 <= gap <= F(upper, UNIT)
        # With the other region read, x is known and t is the allocation to optimize.
        equal = branch_pressures(m,beta,F(1,2),r*t)
        for split in grid:
            alt = branch_pressures(m,beta,split,r*t)
            assert all(sum(equal[:k]) <= sum(alt[:k]) for k in range(1,7))
    return dict(m=str(m), beta=str(beta), original_lower=lower, original_upper=upper,
                reversed_upper=0, nominal_units=UNIT, **physical_widths(m,beta),
                **threshold_ambiguity(m,beta))


def main():
    start = process_time()
    data = [check(m,beta) for m in (F(1,8), F(1,3), F(1,2))
            for beta in (F(1,4), F(1,2), F(3,4))]
    with (HERE/'regional-placement.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(data)
    cpu = process_time()-start
    assert cpu <= 60
    print('Verified nine placement pairs, CPU', round(cpu,2))


if __name__ == '__main__':
    main()
