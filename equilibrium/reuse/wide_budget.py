"""Audit joint meter width and budget with exact compatible pressures."""

import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb
from pathlib import Path

from pair_budget import value
from pair_exact import header, loss, pressure_by_assembly
from saigup_inlet import ROOT
from saigup_layout_transfer import optimize_path, write_rows

SIZES = ((2, 2), (2, 3), (3, 2), (3, 3), (4, 4), (6, 8), (8, 5), (16, 8), (32, 8))


def cap_and_masses(width, ports, factor):
    low = 1 - F(1, 4*width)
    high = 2 - low
    x = factor * width * low / ports
    step = factor * (high - low) / ports
    slope = x*(2+x) / (1+x)**2
    cutoff = 2*loss(x) + (width+F(1, 2))*step*slope
    assert loss(factor*width*high/ports) < cutoff
    assert 2*loss(high/ports) < cutoff < loss(F(7, 10))
    return cutoff, low, high


def table(width, ports, factor, cutoff, low, high):
    @lru_cache(None)
    def doubled_counts(left, right):
        def mass(w, k):
            return factor * (w*low + k*(high-low)) / ports

        if loss(mass(left, left)) + loss(mass(right, right)) <= cutoff:
            return 2 ** (left+right-1), 2 ** (left+right-1)
        counts = [0, 0]
        for i, j in product(range(left+1), range(right+1)):
            decision = loss(mass(left, i)) + loss(mass(right, j)) <= cutoff
            if left == right == width:
                assert decision == (i+j <= width)
            if decision:
                counts[(i+j)%2] += comb(left, i)*comb(right, j)
        return tuple(counts)

    return doubled_counts


def crossing_terms(width, ports, budget, count, world):
    module = ports // 2
    scale = 2 ** (2*width)
    lower = tuple(tuple(sum(count(l, r)) * (scale >> (l+r)) if l and r else 0
                        for r in range(width+1)) for l in range(width+1))
    parity = count(width, width)

    def reward(i, left, right):
        cross = lower[left][right]
        if left == right == width and (i-width)//module == (i+width-1)//module:
            start = i-width
            offset = start % module
            complemented = max(0, min(2*width, offset+2*width-module//2))
            phase = world ^ (start//module) ^ (complemented%2)
            if world != -1:
                cross = 2*parity[phase]
        return scale*max(0, right-1) + cross

    assert ports >= 4*budget*width
    return reward, scale


class RewardTable:
    """Cache the boundary reward computed for each occupied block."""

    def __init__(self, reward):
        self.reward = lru_cache(None)(reward)

    def __getitem__(self, coordinates):
        return self.reward(*coordinates)


def compact_path(ports, budget, width, reward):
    # Same tiling recurrence, with previous widths collapsed to two positive classes.
    # Exact arithmetic is needed when the binomial denominator exceeds int64.
    previous = (0, width-1, width)
    assert all(reward(ports//4, i, j) == reward(ports//4, width-1, j)
               for i, j in product(range(1, width), range(width+1)))
    best = [[[None]*3 for _ in range(budget+1)] for _ in range(ports+1)]
    best[ports][0] = [0, 0, 0]
    for i in reversed(range(ports)):
        for n in range(min(budget, ports-i)+1):
            for state, prev in enumerate(previous):
                candidates = [best[i+1][n][0]]
                if n:
                    for w in range(1, min(width, ports-i)+1):
                        tail = best[i+w][n-1][2 if w == width else 1]
                        if tail is not None:
                            candidates.append(tail + reward(i, prev, w))
                best[i][n][state] = max(x for x in candidates if x is not None)
    return max(best[0][n][0] for n in range(budget+1))


def enumerate_layouts(ports, budget, width, start=0):
    yield ()
    if budget:
        for i in range(start, ports):
            for w in range(1, min(width, ports-i)+1):
                g = tuple(range(i, i+w))
                for rest in enumerate_layouts(ports, budget-1, width, i+w):
                    yield (g, *rest)


def audit_parity(width):
    if width > 3:
        return
    words = list(product((0, 1), repeat=2*width))
    even = [row for row in words if not sum(row)%2]
    odd = [row for row in words if sum(row)%2]
    for subset in combinations(range(2*width), 2*width-1):
        assert Counter(tuple(w[j] for j in subset) for w in even) == Counter(
            tuple(w[j] for j in subset) for w in odd)


def witness(width, budget, factor, cap, low, high, rows):
    k = (budget+1)//2
    a = [high]*(width+1) + [low]*(width-1)
    b = [low]*width + [high]*width
    ports = 8*width*k
    q = [x/ports for x in a*k + [2-x for x in a]*k + b*k + [2-x for x in b]*k]
    groups = [tuple(range(i, i+width)) for i in range(0, width*budget, width)]
    covered = {i for g in groups for i in g}
    sums = [sum(q[i] for i in g) for g in groups]
    error = (factor-1)/(factor+1)
    report = [(1+error)*z for z in sums]
    assert sum(q) == 1 and min(q)>0

    for target in (width-1, ports-2):
        affected = {target, target+1}
        alternative = [F(0)]*ports
        for g, z in zip(groups, sums, strict=True):
            hit = affected.intersection(g)
            if hit:
                assert len(hit) == 1
                alternative[hit.pop()] = factor*z
            else:
                alternative[g[0]] = z
        free = min(affected-covered) if affected-covered else max(set(range(ports))-covered)
        alternative[free] = 1-sum(alternative)
        assert alternative[free] > F(7, 10)
        # Use a positive allocation within a strict opposite-verdict neighborhood.
        blend = F(1, 10**6)
        positive = [(1-blend)*x + blend*y for x, y in zip(alternative, q, strict=True)]
        assert sum(positive) == 1 and min(positive)>0
        for compatible in (q, positive):
            for g, reading in zip(groups, report, strict=True):
                actual = sum(compatible[i] for i in g)
                assert abs(reading-actual) <= error*actual
            pressure_by_assembly(compatible, target)
        before, after = header(q, target), header(positive, target)
        assert before < cap < after
        rows.append((width, budget, str(error), target, str(cap), str(before), str(after),
                     "|".join(map(str, report))))


def verify(width, budget, factor, rows):
    ports = 8*width*((budget+1)//2)
    cutoff, low, high = cap_and_masses(width, ports, factor)
    assert 1-factor*budget*width*high/ports > F(7, 10)
    cap = 1/(1-cutoff)
    counts = table(width, ports, factor, cutoff, low, high)
    delta = F(comb(2*width-1, width-1), 2**(2*width-1))
    base = budget*(width-1)
    optimum = base + (budget-1)*(F(1, 2)+delta)
    gap = (budget-1)*delta/2
    expected = (optimum, optimum, optimum-gap)
    trains = [tuple(tuple(range(i, i+width)) for i in range(s, s+width*budget, width))
              for s in (0, ports//2)]
    small = (width, budget) in SIZES[:3]
    exhaustive = 0
    if small:
        labels = tuple(enumerate_layouts(ports, budget, width))
        exhaustive = len(labels)
    for world, goal in zip((0, 1, -1), expected, strict=True):
        reward, scale = crossing_terms(width, ports, budget, counts, world)
        table_view = RewardTable(reward)
        placement = [F(value(train, table_view), scale) for train in trains]
        if world == -1:
            assert placement == [goal, goal]
        else:
            assert sorted(placement) == [optimum-2*gap, optimum]
        if width <= 8:
            widths = tuple(range(1, width+1))
            best = max(optimize_path(ports, n, widths, table_view.reward)[0] for n in range(budget+1))
        else:
            # Collapse only after verifying every narrower touching class always passes.
            assert all(sum(counts(l,r)) == 2**(l+r) for l,r in product(range(1,width+1), repeat=2)
                       if min(l,r)<width)
            best = compact_path(ports, budget, width, table_view.reward)
        assert F(best, scale) == goal
        if small:
            assert max(value(layout, table_view) for layout in labels) == best
    audit_parity(width)
    if (width,budget) in ((2,2),(4,4),(8,5)):
        witness(width, budget, factor, cap, low, high, rows)
    return width, budget, ports, str((factor-1)/(factor+1)), exhaustive, str(optimum), str(gap), str(gap/optimum)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT)
    args = p.parse_args()
    witnesses = []
    cases = [verify(w,b,t,witnesses) for w,b in SIZES for t in (F(1),F(401,399))]
    write_rows(args.output / "wide-budget.csv", "width budget ports error_rate exhaustive_layouts full_yield "
               "minimax_loss relative_loss", cases)
    write_rows(args.output / "wide-budget-witnesses.csv", "width budget error_rate target cap pressure_pass "
               "pressure_fail common_report", witnesses)
