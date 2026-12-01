"""Bound held-mask pressure and nominal flow shares from published pressure intervals."""
import argparse
import csv
from decimal import Decimal
from fractions import Fraction as F
from io import StringIO
from itertools import pairwise
from math import isqrt
from time import process_time

import numpy as np
from scipy.optimize import linprog

from fixed_flow_four_channel import HERE, masks, read_pressures


ORDER = (1, 4, 3, 2)
PRESSURE_SCALE = 1000
CAPS = {3: F(1), 5: F(5, 2)}
FOLDS = {
    "four pressures": (0, 1, 2, 4),
    "buy case 3": (0, 1, 2, 3, 4),
    "buy case 5": (0, 1, 2, 4, 5),
    "all pressures": (0, 1, 2, 3, 4, 5),
}
SQRT_SCALE = 10**12


def transformed_bounds(pressure, exponent):
    reciprocal = 1 / pressure
    if exponent == 1:
        return reciprocal, reciprocal
    scaled = reciprocal * SQRT_SCALE**2
    rounded = isqrt(scaled.numerator // scaled.denominator)
    floor = F(rounded, SQRT_SCALE)
    return floor, floor if floor * floor == reciprocal else F(rounded + 1, SQRT_SCALE)


def pressure_intervals(intervals, cases, lower_shared, upper_shared, exponent, inner):
    weights = {}
    for case in cases:
        lower, upper = intervals[case]
        if upper <= lower_shared:
            return None
        ends = transformed_bounds(upper - lower_shared, exponent)
        conductance_lower = ends[1 if inner else 0]
        conductance_upper = None
        if lower > upper_shared:
            ends = transformed_bounds(lower - upper_shared, exponent)
            conductance_upper = ends[0 if inner else 1]
        weights[case] = conductance_lower, conductance_upper
    return weights


def cumulative_graph(weights, spans):
    """Close the exact difference constraints; an empty set has a negative cycle."""
    if weights is None:
        return None
    dist = [[F(0) if i == j else None for j in range(5)] for i in range(5)]
    for i in range(4):
        dist[i + 1][i] = F(0)
    for mask, (lower, upper) in weights.items():
        i, j = spans[mask]
        dist[j][i] = min(-lower, dist[j][i]) if dist[j][i] is not None else -lower
        if upper is not None:
            dist[i][j] = min(upper, dist[i][j]) if dist[i][j] is not None else upper
    for k in range(5):
        for i in range(5):
            if dist[i][k] is None:
                continue
            for j in range(5):
                if dist[k][j] is None:
                    continue
                value = dist[i][k] + dist[k][j]
                if dist[i][j] is None or value < dist[i][j]:
                    dist[i][j] = value
        if any(dist[i][i] < 0 for i in range(5)):
            return None
    assert all(entry is not None for row in dist for entry in row)
    return dist


def gap_bounds(dist, span):
    i, j = span
    return -dist[j][i], dist[i][j]


def extremal_candidates(dist):
    """Every anchored shortest-path potential is feasible."""
    states = [tuple(b - a for a, b in pairwise(row)) for row in dist]
    centre = tuple(sum(entries) / 5 for entries in zip(*states, strict=True))
    if min(centre) == 0:
        return []
    # Maintain strictly positive branch conductances in all physical examples.
    return [tuple(F(999_999, 1_000_000) * x + F(1, 1_000_000) * middle
                  for x, middle in zip(state, centre, strict=True))
            for state in states]


def predict(active, conductances, s, exponent):
    total = sum(g for g, branch in zip(conductances, ORDER, strict=True) if branch in active)
    return s + total**(-exponent)


def independent_check(intervals, open_sets, spans, cases, exponent):
    """Compare each interval-graph result with LPs in individual branch conductances."""
    comparisons = 0
    for raw in (0, 25, 100, 175, 250, 350, 450):
        s = F(raw, PRESSURE_SCALE)
        exact = cumulative_graph(pressure_intervals(intervals, cases, s, s, exponent, False), spans)
        rhs, cons = [], []
        valid = True
        for case in cases:
            lower, upper = (float(p - s) for p in intervals[case])
            if upper <= 0:
                valid = False
                break
            row = np.array([int(i in open_sets[case]) for i in ORDER], dtype=float)
            if lower > 0:
                cons.append(row)
                rhs.append(lower**(-1 / exponent))
            cons.append(-row)
            rhs.append(-upper**(-1 / exponent))
        if not valid:
            assert exact is None
            continue
        baseline = linprog(np.zeros(4), A_ub=cons, b_ub=rhs, bounds=(0, None), method="highs")
        comparisons += 1
        assert baseline.status in (0, 2) and baseline.success == (exact is not None)
        if exact is None:
            continue
        for case, open_set in enumerate(open_sets):
            row = np.array([int(i in open_set) for i in ORDER], dtype=float)
            low = linprog(row, A_ub=cons, b_ub=rhs, bounds=(0, None), method="highs")
            high = linprog(-row, A_ub=cons, b_ub=rhs, bounds=(0, None), method="highs")
            comparisons += 2
            assert low.success and high.success
            lo, hi = gap_bounds(exact, spans[case])
            np.testing.assert_allclose((low.fun, -high.fun), (float(lo), float(hi)), atol=2e-9, rtol=0)
    return comparisons


def show_number(number, scale=1):
    return "" if number is None else f"{float(number * scale):.8f}"


def show_bound(number, scale, upper):
    if number is None:
        return ""
    scaled = number * scale * 10**8
    ticks = -(-scaled.numerator // scaled.denominator) if upper else scaled.numerator // scaled.denominator
    return f"{Decimal(ticks).scaleb(-8):.8f}"


def analyze(intervals, open_sets, spans, cases, exponent, shared_allowed):
    step = F(1, PRESSURE_SCALE)
    end = intervals[0][1]
    breaks = [step * i for i in range(int(end / step) + 1)] + [end] if shared_allowed else []
    bin_edges = list(pairwise(breaks)) if shared_allowed else [(F(0), F(0))]
    targets = tuple(case for case in CAPS if case not in cases)
    lower = {case: None for case in targets}
    upper = {case: None for case in targets}
    finite = {case: True for case in targets}
    possible_zero = {case: False for case in targets}
    examples = {case: {} for case in targets}
    outer_fractions = [(None, None)] * 4
    sample_fractions = [(None, None)] * 4
    outer_s = (None, None)
    exact_s = (None, None)
    feasible = 0
    for left, right in bin_edges:
        dist = cumulative_graph(pressure_intervals(intervals, cases, left, right, exponent, False), spans)
        if dist is None:
            continue
        feasible += 1
        outer_s = (left if outer_s[0] is None else outer_s[0], right)
        for case in targets:
            lo, hi = gap_bounds(dist, spans[case])
            p_low = left + hi**(-exponent)
            lower[case] = p_low if lower[case] is None else min(p_low, lower[case])
            if not lo:
                finite[case] = False
            else:
                p_high = right + lo**(-exponent)
                upper[case] = p_high if upper[case] is None else max(p_high, upper[case])
        if not targets:
            total_low, total_high = gap_bounds(dist, spans[0])
            for i, (lo, hi) in enumerate(outer_fractions):
                g_low, g_high = gap_bounds(dist, (i, i + 1))
                low, high = g_low / total_high, min(F(1), g_high / total_low)
                outer_fractions[i] = (low if lo is None else min(low, lo), high if hi is None else max(high, hi))

        for s in sorted({left, (left + right) / 2}):
            exact = cumulative_graph(pressure_intervals(intervals, cases, s, s, exponent, True), spans)
            if exact is None:
                continue
            exact_s = (s if exact_s[0] is None else exact_s[0], s)
            candidates = extremal_candidates(exact)
            for vector in candidates:
                assert all(intervals[k][0] <= predict(open_sets[k], vector, s, exponent) <= intervals[k][1]
                           for k in cases)
                for case in targets:
                    pred = predict(open_sets[case], vector, s, exponent)
                    verdict = "accept" if pred <= CAPS[case] else "reject"
                    past = examples[case].get(verdict)
                    if past is None or (pred < past[0] if verdict == "accept" else pred > past[0]):
                        examples[case][verdict] = (pred, s, vector)
                if not targets:
                    for i, (lo, hi) in enumerate(sample_fractions):
                        share = vector[i] / sum(vector)
                        sample_fractions[i] = (share if lo is None else min(lo, share),
                                               share if hi is None else max(hi, share))
            for case in targets:
                if possible_zero[case] or not candidates or gap_bounds(exact, spans[case])[0] != 0:
                    continue
                i, j = spans[case]
                boundary = tuple(b - a for a, b in pairwise(exact[j]))
                assert min(boundary) == 0 and sum(boundary[i:j]) == 0
                assert all(intervals[k][0] <= predict(open_sets[k], boundary, s, exponent) <= intervals[k][1]
                           for k in cases)
                # The two vectors at one shared loss give an admissible segment tending to infinite pressure.
                examples[case]["unbounded endpoint"] = (None, s, boundary)
                examples[case]["matching interior"] = (predict(open_sets[case], candidates[0], s, exponent),
                                                       s, candidates[0])
                possible_zero[case] = True
    return (feasible, outer_s, exact_s, lower, upper, finite, possible_zero, examples,
            outer_fractions, sample_fractions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare regenerated results byte for byte")
    args = parser.parse_args()
    start = process_time()
    open_sets = [set(ORDER) - set(blocked) for blocked in masks()]
    spans = [(min(indices), max(indices) + 1) for indices in
             [[i for i, branch in enumerate(ORDER) if branch in active] for active in open_sets]]
    assert all(set(ORDER[i:j]) == active for (i, j), active in zip(spans, open_sets, strict=True))
    data, radius = read_pressures()
    intervals = [((measured - radius) / PRESSURE_SCALE, (measured + radius) / PRESSURE_SCALE)
                 for measured, _ in data]
    buffers = [StringIO() for _ in range(3)]
    summary, witness, shares = (csv.writer(buffer, lineterminator="\n") for buffer in buffers)
    summary.writerow(("label", "calibration_masks", "exponent", "shared_allowed", "target",
                      "observed_mbar", "digitization_radius_mbar", "cap_mbar", "outer_low_mbar",
                      "outer_high_mbar", "proved_unbounded", "accept_witness", "reject_witness",
                      "outer_shared_low_mbar", "outer_shared_high_mbar", "inner_shared_low_mbar",
                      "inner_shared_high_mbar", "feasible_outer_bins"))
    witness.writerow(("label", "exponent", "shared_allowed", "target", "verdict", "predicted_mbar",
                      "shared_normalized", *(f"g{branch}" for branch in ORDER)))
    shares.writerow(("exponent", "shared_allowed", "branch", "outer_low", "outer_high",
                     "witness_low", "witness_high"))
    lps = 0
    branch_four_ranges = {}
    for label, cases in FOLDS.items():
        for exponent in (1, 2):
            lps += independent_check(intervals, open_sets, spans, cases, exponent)
            for allowed in (False, True):
                assert process_time() - start < 120, "budget exhausted"
                (count, outer_s, inner_s, lower, upper, finite, unbounded, examples,
                 outer_fractions, sample_fractions) = analyze(intervals, open_sets, spans, cases, exponent, allowed)
                s_fields = tuple(show_number(x, PRESSURE_SCALE) for x in (*outer_s, *inner_s))
                for case in lower:
                    summary.writerow((label, " ".join(map(str, cases)), exponent, int(allowed), case,
                                      show_number(data[case][0]), show_number(radius),
                                      show_number(CAPS[case], PRESSURE_SCALE), show_bound(lower[case], PRESSURE_SCALE, False),
                                      show_bound(upper[case], PRESSURE_SCALE, True) if finite[case] else "unbounded",
                                      int(unbounded[case]), int("accept" in examples[case]), int("reject" in examples[case]),
                                      *s_fields, count))
                    for verdict, (pred, s, vector) in examples[case].items():
                        witness.writerow((label, exponent, int(allowed), case, verdict,
                                          show_number(pred, PRESSURE_SCALE), s, *vector))
                if not lower:
                    summary.writerow((label, " ".join(map(str, cases)), exponent, int(allowed),
                                      "", "", "", "", "", "", "", "", "", *s_fields, count))
                    for branch, outer, sample in zip(ORDER, outer_fractions, sample_fractions, strict=True):
                        shares.writerow((exponent, int(allowed), branch,
                                         show_bound(outer[0], 1, False), show_bound(outer[1], 1, True),
                                         *(show_number(x) for x in sample)))
                        if allowed and branch == 4 and count:
                            branch_four_ranges[exponent] = outer
    for stem, buffer in zip(("summary", "witnesses", "shares"), buffers, strict=True):
        path = HERE / f"four-channel-shared-loss-{stem}.csv"
        data = buffer.getvalue().encode()
        if args.verify:
            assert path.read_bytes() == data, path
        else:
            path.write_bytes(data)
    elapsed = process_time() - start
    assert elapsed < 120
    gap = branch_four_ranges[2][0] - branch_four_ranges[1][1]
    assert gap > 0
    print(f"Branch 4 outer intervals separated by at least {float(100 * gap):.5f} percentage points.")
    print(f"{lps} independent LP solves, {elapsed:.3f} CPU seconds.")


if __name__ == "__main__":
    main()
