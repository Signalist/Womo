"""Exact audit of all layouts with up to two contiguous sum meters."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path

from group_width import threshold_gap
from saigup_inlet import ROOT
from saigup_layout_transfer import write_rows


def pass_counts(b, left, right, threshold):
    """Counts in even and odd populations on a window covering one module's bits."""
    x = F(1) - F(1, 4 * b)
    step = F(1, 2 * b)
    counts = [0, 0]
    for a in range(left + 1):
        for c in range(right + 1):
            upper = (left * x + step * a) ** 2 + (right * x + step * c) ** 2
            if upper < threshold:
                counts[(a + c) % 2] += comb(left, a) * comb(right, c)
    return counts


def crossing_yields(b, threshold):
    iid = {}
    for left, right in product(range(1, b + 1), repeat=2):
        counts = pass_counts(b, left, right, threshold)
        iid[left, right] = F(sum(counts), 2 ** (left + right))
    parity = tuple(F(k, 2 ** (2 * b - 1)) for k in pass_counts(b, b, b, threshold))
    return iid, parity


def expected(b, left, right, iid, parity):
    start, end = left
    other, finish = right
    base = end - start + finish - other - 2
    if end != other:
        return (F(base), F(base))
    n, p = end - start, finish - other
    if n == p == b and start // (4 * b) == (finish - 1) // (4 * b):
        # A full window within one module contains each bit once. Every
        # complemented port flips its parity, and the two populations swap.
        flipped = sum(i % (4 * b) >= 2 * b for i in range(start, finish)) % 2
        phase = (start // (4 * b)) ^ flipped
        return (base + parity[phase], base + parity[1 - phase])
    value = base + iid[n, p]
    return (value, value)


def enumerate_observed_windows(b, threshold, iid, parity):
    """Check overlapping and boundary windows directly on finite physical populations."""
    bits = [list(filter(lambda row: sum(row) % 2 == p, product((0, 1), repeat=2 * b))) for p in (0, 1)]
    unit = F(1, 8 * b)
    x, step = F(1) - F(1, 4 * b), F(1, 2 * b)
    lengths = list(product(range(1, b + 1), repeat=2))
    t = F(401, 399)
    cap = 1 + (t * unit) ** 2 * threshold
    for phase in (0, 1):
        observed = Counter()
        for a, c in product(bits[phase], bits[1 - phase]):
            whole = a + tuple(1 - v for v in a) + c + tuple(1 - v for v in c)
            q = [(x + step * v) * unit for v in whole]
            assert all(F(1) / r - 1 > 0 for r in q) and sum(q) == 1
            # Independently verify actual pressure for every adjacent throttle.
            assert all(
                1 / (1 - sum(v * v / (1 + v) for v in q[j : j + 2])) < cap for j in range(len(q) - 1)
            )
            for n, p in lengths:
                for start in range(8 * b - n - p + 1):
                    end, finish = start + n, start + n + p
                    left = n * x + step * sum(whole[start:end])
                    right = p * x + step * sum(whole[end:finish])
                    if left**2 + right**2 < threshold:
                        observed[(start, end, finish)] += 1
        for n, p in lengths:
            for start in range(8 * b - n - p + 1):
                end, finish = start + n, start + n + p
                val = expected(b, (start, end), (end, finish), iid, parity)[phase]
                assert F(observed[(start, end, finish)], len(bits[0]) ** 2) == val - n - p + 2


def verify_common_rejecting_state(m, cap):
    # Same contacts, imposed flow and pressure cap as in both populations.
    p0 = cap - F(3, 2 * m * m)
    q = F(1, m)
    assert p0 > 1 and p0 / q - 1 > 0
    # Even exact flows give a trial interval straddling the cap.
    low = p0 / (1 - q * q / p0)
    actual = p0 / (1 - 2 * q * q / (p0 + q))
    assert low < cap < actual


def audit(b):
    m = 8 * b
    t = F(401, 399)
    x = F(b) - F(1, 4)
    threshold = 2 * x**2 + (x / b) * (b - F(1, 2))
    group_max = b + F(1, 4)
    assert group_max**2 < threshold
    assert 2 * (1 + F(1, 4 * b)) ** 2 < t * t * threshold
    assert (1 - 2 * t * group_max / m) ** 2 > (t / m) ** 2 * threshold
    verify_common_rejecting_state(m, 1 + (t / m) ** 2 * threshold)
    iid, parity = crossing_yields(b, threshold)
    assert F(0) < min(parity) < iid[b, b] < max(parity)
    if b <= 3:
        enumerate_observed_windows(b, threshold, iid, parity)
    groups = [(i, i + n) for n in range(1, b + 1) for i in range(m - n + 1)]
    values = [(F(0), F(0))]
    values.extend((F(end - start - 1),) * 2 for start, end in groups)
    for first, second in combinations(groups, 2):
        left, right = sorted((first, second))
        if left[1] <= right[0]:
            values.append(expected(b, left, right, iid, parity))
    best = 2 * b - 2 + max(parity)
    gap = threshold_gap(b)
    assert max(k for k, _ in values) == max(k for _, k in values) == best
    assert all(
        (a == best and c == best - gap) or (c == best and a == best - gap) or (a < best and c < best)
        for a, c in values
    )
    opt = sum(a == best for a, _ in values)
    assert opt == sum(c == best for _, c in values) > 0
    assert min(max(best - a, best - c) for a, c in values) == gap / 2
    assert max((a + c) / 2 for a, c in values) == best - gap / 2
    return b, len(values), opt, str(best), str(gap), str(gap / 2), str(gap / 2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "group-optimum.csv")
    args = p.parse_args()
    write_rows(
        args.output,
        "width feasible_layouts optima_per_world full_information_yield ranking_gap deterministic_regret randomized_regret",
        [audit(b) for b in range(2, 7)],
    )
