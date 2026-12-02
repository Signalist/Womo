"""Check the pressure-dependent read bounds for cyclic blockage windows."""

import argparse
import csv
from fractions import Fraction as F
from math import ceil, floor, gcd
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from pressure_cap_cover import cover, decide
from pressure_margin_reads import POLICIES, dot, null_direction, observe, pressure_from_hit
from pressure_margin_reads import solve_pressure


OUT = Path(__file__).with_name("pressure-window-reads.csv")
CASES = ((1, 8, 1), (1, 9, 4), (1, 12, 6), (1, 12, 11), (2, 8, 4),
         (2, 48, 2), (2, 48, 24), (2, 48, 36), (2, 48, 47))
SLACKS = (F(0), F(1, 4), F(3, 4), F(1), F(2), F(4), F(8), F(16))
BETA = F(1, 2)
ACTIVE_DROP = F(3, 4)


def cyclic_window(ring, start, width):
    return frozenset(ring[(start + offset) % len(ring)] for offset in range(width))


def block_pairs(regions, width, slack):
    """Select row differences with disjoint positive and negative blocks."""
    pairs = []
    h = floor(slack) + 1
    for ring in regions:
        size = len(ring)
        if h > min(width, size - width):
            continue
        used = set()
        for start in range(0, size - h + 1, h):
            left = cyclic_window(ring, start, h)
            right = cyclic_window(ring, start + width, h)
            if used.isdisjoint(left | right):
                assert left.isdisjoint(right)
                used.update(left | right)
                pairs.append((left, right))
    return pairs


def verify_rivals(regions, center, budget, catalogue, threshold):
    """Use a separate LP to find a physical counterexample to each sampled transcript."""
    n = len(center)
    region_rows = [tuple(int(i in ring) for i in range(n)) for ring in regions]
    masks = [tuple(int(i in mask) for i in range(n)) for mask, _ in catalogue]
    threshold_pressure = pressure_from_hit(BETA * threshold, ACTIVE_DROP)
    for policy in POLICIES:
        rows, replies = observe(center, regions, budget, policy)
        equalities = region_rows + rows
        values = [dot(row, center) for row in equalities]
        for target in masks:
            fit = linprog(-np.array(target), A_eq=equalities,
                          b_eq=np.array(values, dtype=float), method="highs")
            assert fit.success
            if -fit.fun <= float(threshold) + 1e-8:
                continue
            vertex = tuple(F(float(value)).limit_denominator(10**7) for value in fit.x)
            assert min(vertex) >= 0
            assert [dot(row, vertex) for row in equalities] == values
            hit = dot(target, vertex)
            mix = (hit - threshold) / (2 * (hit - dot(target, center)))
            rival = tuple(mix * p + (1 - mix) * q for p, q in zip(center, vertex, strict=True))
            assert min(rival) > 0 and observe(rival, regions, budget, policy) == (rows, replies)
            assert solve_pressure(rival, catalogue, ACTIVE_DROP) > threshold_pressure
            break
        else:
            raise AssertionError(f"All window maxima fit inside {threshold} for {policy}")
    return len(POLICIES)


def verify_half_ring(regions, center, paired, catalogue, threshold, slack):
    """Construct exact rivals at the sharp budget on the 96-branch network."""
    axis = tuple(range(len(paired)))
    scale = (1 + slack) / (2 * len(center))
    threshold_pressure = pressure_from_hit(BETA * threshold, ACTIVE_DROP)
    for policy in POLICIES:
        rows, replies = observe(center, regions, len(paired) - 1, policy)
        matrix = [[sum(row[i] for i in left) - sum(row[i] for i in right)
                   for left, right in paired] for row in rows]
        coefficients = null_direction(matrix, axis)
        magnitude = max(abs(value) for value in coefficients.values())
        direction = [F(0)] * len(center)
        for index, value in coefficients.items():
            left, right = paired[index]
            for i in left:
                direction[i] = value / magnitude
            for i in right:
                direction[i] = -value / magnitude
        assert all(sum(direction[i] for i in ring) == 0 for ring in regions)
        mask = max((mask for mask, _ in catalogue), key=lambda mask: abs(sum(direction[i] for i in mask)))
        sign = -1 if sum(direction[i] for i in mask) < 0 else 1
        rival = tuple(p + sign * scale * v for p, v in zip(center, direction, strict=True))
        assert min(rival) > 0 and observe(rival, regions, len(paired) - 1, policy) == (rows, replies)
        assert solve_pressure(rival, catalogue, ACTIVE_DROP) > threshold_pressure
    return len(POLICIES)


def results():
    old_cap = F(37583, 36860)
    old_margin = F(108, 9215)
    old_threshold = (1 - ACTIVE_DROP / (old_cap + old_margin - 1 + ACTIVE_DROP)) / BETA
    for count, size, width in CASES:
        n = count * size
        regions = [tuple(range(start, start + size)) for start in range(0, n, size)]
        masses = [F(1, count)] * count
        center = (F(1, n),) * n
        known = dict(zip(map(frozenset, regions), masses, strict=True))
        masks = [cyclic_window(ring, start, width) for ring in regions for start in range(size)]
        catalogue = [(mask, BETA) for mask in masks]
        nominal_pressure = solve_pressure(center, catalogue, ACTIVE_DROP)
        assert nominal_pressure == pressure_from_hit(BETA * width / n, ACTIVE_DROP)
        period = gcd(size, width)
        direct_reads = count * (size - period)
        read_rows = [mask for i, mask in enumerate(masks) if i % size >= period]
        rows = np.array([[int(i in mask) for i in range(n)] for mask in [*known, *read_rows]])
        assert np.linalg.matrix_rank(rows) == direct_reads + count
        for ring_i, ring in enumerate(regions):
            for residue in range(period):
                partition = masks[ring_i * size + residue:(ring_i + 1) * size:period]
                assert all(sum(i in mask for mask in partition) == width // period for i in ring)

        thresholds = [("width sweep", slack, BETA * (width + slack / 2) / n)
                      for slack in SLACKS if slack < size - width]
        if (count, size, width) == (2, 48, 2):
            low = 1 - ACTIVE_DROP / (old_cap - old_margin - 1 + ACTIVE_DROP)
            thresholds.append(("archived cap", n * old_threshold - width, low))
        for name, slack, low in thresholds:
            threshold = (width + slack) / n
            high = BETA * threshold
            promised = slack > 0
            assert nominal_pressure <= pressure_from_hit(low, ACTIVE_DROP)
            margin = (pressure_from_hit(high, ACTIVE_DROP) - pressure_from_hit(low, ACTIVE_DROP)) / 2
            pools = cover(regions, masses, BETA, width, high, promised)
            assert all(any(mask <= pool for pool in pools) for mask in masks)
            decision, group_reads = decide(lambda group: sum(center[i] for i in group),
                                           known, pools, masks, BETA, low, high)
            assert decision == "pass" and group_reads == len(pools)

            support = count * (ceil(size / (width + slack)) - 1)
            complement = count * (ceil(F(size, size - width)) - 1)
            paired = block_pairs(regions, width, slack)
            if paired:
                h = floor(slack) + 1
                assert slack < h
                # The two translated window rows differ on precisely these blocks.
                for left, right in paired:
                    ring = next(ring for ring in regions if left <= set(ring))
                    start = ring.index(min(left))
                    a, b = cyclic_window(ring, start, width), cyclic_window(ring, start + h, width)
                    assert a - b == left and b - a == right
                assert len(paired) >= count * ceil(F(size // h, 5))
            lower = direct_reads if not promised else max(support, complement, len(paired))
            upper = min(direct_reads, group_reads)
            assert 1 <= lower <= upper
            assert lower >= n / (10 * (1 + slack))
            assert upper <= ceil(2 * n / (1 + slack))
            checks = verify_rivals(regions, center, lower - 1, catalogue, threshold) if n <= 16 else 0
            if (count, size, width) == (2, 48, 24) and 0 < slack < 1:
                checks = verify_half_ring(regions, center, paired, catalogue, threshold, slack)
            yield (name, count, size, width, slack, margin, support, complement, len(paired),
                   lower, group_reads, direct_reads, upper, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare with the archived table")
    args = parser.parse_args()
    header = ("source", "regions", "region_size", "window_width", "slack", "normalized_margin",
              "support_lower", "complement_lower", "difference_lower", "lower", "group_reads",
              "window_basis_reads", "upper", "rival_transcripts")
    rows = [header] + [tuple(map(str, row)) for row in results()]
    if args.verify:
        with OUT.open(newline="") as stream:
            assert rows == [tuple(row) for row in csv.reader(stream)]
    else:
        with OUT.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
    print(f"Checked {len(rows) - 1} window budgets and {sum(int(row[-1]) for row in rows[1:])} rival transcripts.")
