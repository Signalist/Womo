"""Audit the 2b inlet information threshold for contiguous b-port meters."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path

from saigup_layout_transfer import write_rows
from saigup_inlet import ROOT


def module(bits, b):
    m = 8 * b
    low = F(1, 4 * b * m)
    high = F(2, m) - low
    return tuple(high if bit else low for bit in bits)


def certificates(shares, b):
    m = 8 * b
    t = F(401, 399)
    cap = 1 + F(2, m * m)
    counts = []
    for scale in (F(1), t):
        z = [sum(shares[:b]), sum(shares[b:])]
        lower = [x / scale for x in z]
        upper = [x * scale for x in z]
        # Realizability of the local decisive endpoints even with conservation:
        # the measured mass leaves enough flow in the many unread branches.
        assert sum(upper) < 1 - F(2, m)
        inside = []
        for lo, hi in zip(lower, upper, strict=True):
            energy_lo = lo * lo / 2 if b == 2 else 0
            inside.append(1 if 1 + hi * hi < cap else -1 if 1 / (1 - energy_lo / 2) > cap else 0)
        crossing = int(1 + sum(x * x for x in upper) < cap)
        counts.append((inside, crossing))
    assert counts[0] == counts[1]
    return counts[-1]


def threshold_gap(b):
    # Put the crossing pass threshold between b-1 and b high branches.
    # Its cap differs from the uniform-flow cap in the first construction.
    m = 8 * b
    t = F(401, 399)
    eps = F(1, 4 * b)
    x = b * (1 - eps)
    step = 2 * eps
    threshold = 2 * x * x + 2 * x * step * (b - F(1, 2))
    verified = [0, 0]
    for k in range(b + 1):
        for j in range(b + 1):
            left, right = x + step * k, x + step * j
            spare = 1 - t * (left + right) / m
            assert spare > 0 and spare**2 > (t/m)**2 * threshold
            upper = (t / m) ** 2 * (left * left + right * right)
            event = upper < (t / m) ** 2 * threshold
            assert event == (k + j < b)
            verified[(k + j) % 2] += int(event) * comb(b, k) * comb(b, j)
    diff = F(verified[0] - verified[1], 2 ** (2 * b - 1))
    assert diff == (-1) ** (b - 1) * F(comb(2 * b - 1, b - 1), 2 ** (2 * b - 1))
    return abs(diff)


def verify(b):
    n = 2 * b
    by_parity = [[], []]
    for bits in product((0, 1), repeat=n):
        q = module(bits, b)
        p = sum(bits) % 2
        interior, crossing = certificates(q, b)
        assert 0 < min(q) <= max(q) < 1
        assert 2 * sum(x + (F(2, 8 * b) - x) for x in q) == 1
        assert crossing == int(not any(bits))
        true_crossing = 1 / (1 - sum(v * v / (1 + v) for v in q[b - 1 : b + 1]))
        cap = 1 + F(2, (8 * b) ** 2)
        if crossing:
            assert true_crossing < cap
        for k, verdict in enumerate(interior):
            for j in range(k * b, (k + 1) * b - 1):
                pressure = 1 / (1 - sum(v * v / (1 + v) for v in q[j : j + 2]))
                assert verdict == 0 or (verdict == 1) == (pressure < cap)
        by_parity[p].append((bits, (b - 1) * sum(x != 0 for x in interior), crossing))
    for coords in combinations(range(n), n - 1):
        observed = [Counter(tuple(bits[k] for k in coords) for bits, _, _ in vals) for vals in by_parity]
        assert observed[0] == observed[1]
    interior, total = [], []
    for vals in by_parity:
        interior.append(F(sum(x for _, x, _ in vals), len(vals)))
        total.append(F(sum(x + y for _, x, y in vals), len(vals)))
    assert interior[0] == interior[1] and total[0] - total[1] == F(1, 2 ** (n - 1))
    return (
        b,
        8 * b,
        2 ** (2 * b - 1),
        str(interior[0]),
        str(total[0]),
        str(total[1]),
        str(total[0] - total[1]),
        str(threshold_gap(b)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "group-width.csv")
    args = p.parse_args()
    rows = [verify(b) for b in range(2, 7)]
    write_rows(
        args.output,
        "width ports states_per_parity common_internal even odd reversal_gap balanced_cap_gap",
        rows,
    )
