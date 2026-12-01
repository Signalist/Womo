"""Bound which unobserved one-read reports would settle measured pressure verdicts."""
import argparse
import csv
from fractions import Fraction as F
from functools import lru_cache
from io import StringIO
from itertools import combinations, pairwise, product
from time import process_time

import numpy as np
from scipy.optimize import linprog

from fixed_flow_four_channel import HERE, masks, read_pressures
from four_channel_shared_loss import CAPS, FOLDS, ORDER, PRESSURE_SCALE, cumulative_graph, gap_bounds, show_bound


S_STEP = F(10, PRESSURE_SCALE)
M_STEP = F(1, 32)
ROUND_SCALE = 10**10
RATIO_FLOOR = F(1, ROUND_SCALE)
PROBES = tuple((branch, i, i + 1) for i, branch in enumerate(ORDER)) + (("3+4", 1, 3),)


def integer_root(value, order):
    if not value or order == 1:
        return value
    root = 1 << ((value.bit_length() + order - 1) // order)
    while True:
        new = ((order - 1) * root + value // root ** (order - 1)) // order
        if new >= root:
            assert root**order <= value < (root + 1)**order
            return root
        root = new


@lru_cache(maxsize=None)
def conductance_round(pressure, m):
    """Enclose pressure**(-m) by rational endpoints using an exact integer root."""
    assert pressure > 0
    power, order = m.numerator, m.denominator
    scaled = (1 / pressure) ** power * ROUND_SCALE**order
    root = integer_root(scaled.numerator // scaled.denominator, order)
    low, high = F(root, ROUND_SCALE), F(root + 1, ROUND_SCALE)
    return low, low if root**order == scaled else high


def conductance_interval(interval, loss, reciprocal, inner, common=False):
    p_lower, p_upper = interval
    s_lower, s_upper = loss
    m_lower, m_upper = reciprocal
    if p_upper <= s_lower:
        return None
    maximum_pressure = p_upper - s_lower
    # A common vector must satisfy every exponent, so intersect instead of enclosing.
    m = m_upper if (maximum_pressure >= 1) != common else m_lower
    lo = conductance_round(maximum_pressure, m)[int(inner)]
    hi = None
    if p_lower > s_upper:
        minimum_pressure = p_lower - s_upper
        m = m_lower if (minimum_pressure >= 1) != common else m_upper
        hi = conductance_round(minimum_pressure, m)[int(not inner)]
    return lo, hi


def constraints(pressure_intervals, cases, loss, reciprocal, inner, common=False):
    weights = {}
    for case in cases:
        result = conductance_interval(pressure_intervals[case], loss, reciprocal, inner, common)
        if result is None:
            return None
        weights[case] = result
    if inner:
        weights.update({6 + i: (RATIO_FLOOR, None) for i in range(4)})
    return weights


def with_cap(weights, target, accepted, loss, reciprocal, inner):
    if weights is None:
        return None
    lower, upper = conductance_interval((CAPS[target], CAPS[target]), loss, reciprocal, inner)
    bound = (lower, None) if accepted else (F(0), upper - RATIO_FLOOR if inner else upper)
    return {**weights, target: bound}


def max_normalized_gap(dist, i, j, total_interval):
    """Maximize a difference over nominal conductance without repeated graph closure."""
    terms = ((dist[i][j], 0), (dist[i][0] + dist[4][j], 1), (dist[i][4] + dist[0][j], -1))
    lo, hi = total_interval
    points = {lo, hi}
    for (a, b), (c, d) in combinations(terms, 2):
        cross = (c - a) / (b - d)
        if lo < cross < hi:
            points.add(cross)
    return max((min(a / total + b for a, b in terms), total) for total in points)


def normalized_gaps(dist):
    totals = gap_bounds(dist, (0, 4))
    assert totals[0] > 0
    ranges = []
    for _, i, j in PROBES:
        neg_low, t0 = max_normalized_gap(dist, j, i, totals)
        high, t1 = max_normalized_gap(dist, i, j, totals)
        assert 0 <= -neg_low <= high <= 1
        ranges.append(((-neg_low, high), (t0, t1)))
    return ranges


def check_linear_fractional(weights, spans, ranges):
    rows = []
    for case, (low, high) in weights.items():
        i, j = spans[case]
        mask = [int(i <= col < j) for col in range(4)]
        rows.append([-v for v in mask] + [float(low)])
        if high is not None:
            rows.append(mask + [-float(high)])
    for (_, i, j), ((lo, hi), _) in zip(PROBES, ranges, strict=True):
        objective = np.array([int(i <= column < j) for column in range(5)])
        for sign, expected in ((1, lo), (-1, hi)):
            result = linprog(sign * objective, A_ub=rows, b_ub=np.zeros(len(rows)),
                             A_eq=[[1, 1, 1, 1, 0]], b_eq=[1], bounds=(0, None), method="highs")
            assert result.success, result.message
            assert abs(sign * result.fun - float(expected)) < 3e-9, (i, result.fun, expected)
    return 2 * len(PROBES)


def pressure_product(conductance, pressure, loss, m):
    if pressure <= loss:
        return F(0)
    return conductance**m.denominator * (pressure - loss)**m.numerator


def check_endpoints(weights, spans, ranges, intervals, cases, cap_test, s, m):
    checked = 0
    for (_, i, j), ((lo, hi), (t0, t1)) in zip(PROBES, ranges, strict=True):
        for expected, t, anchor in ((lo, t0, j), (hi, t1, i)):
            dist = cumulative_graph({**weights, 0: (t, t)}, spans)
            vector = tuple(b - a for a, b in pairwise(dist[anchor]))
            assert min(vector) > 0 and sum(vector) == t and sum(vector[i:j]) / t == expected
            for case in cases:
                a, b = spans[case]
                g = sum(vector[a:b])
                lower, upper = intervals[case]
                assert pressure_product(g, lower, s, m) <= 1 <= pressure_product(g, upper, s, m)
            if cap_test is not None:
                target, accepted = cap_test
                a, b = spans[target]
                score = pressure_product(sum(vector[a:b]), CAPS[target], s, m)
                assert score >= 1 if accepted else score < 1
            checked += 1
    return checked


def union(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(hi, merged[-1][1])
        else:
            merged.append((lo, hi))
    return merged


def dilation(intervals, radius):
    # Physical share coordinates are in [0,1], whereas a noisy report can be outside.
    return union((lo - radius, hi + radius) for lo, hi in intervals)


def minus(left, right):
    result = []
    for lo, hi in left:
        remaining = lo
        for a, b in right:
            if b <= remaining or a >= hi:
                continue
            if a > remaining:
                result.append((remaining, a))
            remaining = max(remaining, b)
            if remaining >= hi:
                break
        if remaining < hi:
            result.append((remaining, hi))
    return result


def intersection(left, right):
    return union((max(lo, a), min(hi, b)) for lo, hi in left for a, b in right if max(lo, a) < min(hi, b))


def length(intervals):
    return sum(hi - lo for lo, hi in intervals)


def parameter_edges(source, fine):
    step = S_STEP / 2 if fine else S_STEP
    exponent_step = M_STEP / 2 if fine else M_STEP
    end = source[0][1]
    losses = [step * i for i in range(int(end / step) + 1)] + [end]
    exponents = [exponent_step * i for i in range(int(1 / (2 * exponent_step)), int(1 / exponent_step) + 1)]
    return losses, exponents


def compute(source, spans, losses, reciprocals):
    tests = (None, (3, True), (3, False), (5, True), (5, False))
    stored = {(kind, test, i): [] for kind, test, i in product(("inner", "outer"), tests, range(len(PROBES)))}
    found_fixed = set()
    nlp = nwitness = 0

    def add(loss, reciprocal, inner, verify):
        nonlocal nlp, nwitness
        for test in tests:
            cases = FOLDS["all pressures"] if test is None else FOLDS["four pressures"]
            weights = constraints(source, cases, loss, reciprocal, inner)
            if test is not None:
                weights = with_cap(weights, *test, loss, reciprocal, inner)
            dist = cumulative_graph(weights, spans)
            if dist is None:
                continue
            ranges = normalized_gaps(dist)
            for i, (gap, _) in enumerate(ranges):
                stored["inner" if inner else "outer", test, i].append(gap)
            if inner and test is None:
                found_fixed.add(reciprocal[0])
            if verify:
                nlp += check_linear_fractional(weights, spans, ranges)
                if inner:
                    nwitness += check_endpoints(weights, spans, ranges, source, cases, test, loss[0], reciprocal[0])

    sampled = set()
    start = process_time()
    for index, (s, m) in enumerate(product(pairwise(losses), pairwise(reciprocals))):
        assert process_time() - start < 120, "CPU budget exhausted"
        add(s, m, False, index % 233 == 0)
        middle = sum(s)/2, sum(m)/2
        points = ((s[0], m[0]), (s[0], m[1]), middle)
        for s0, m0 in points:
            if (s0, m0) not in sampled:
                add((s0, s0), (m0, m0), True, index % 113 == 0)
                sampled.add((s0, m0))
    assert all(stored.values())
    return {key: union(values) for key, values in stored.items()}, found_fixed, nlp, nwitness


def contained(left, right):
    return all(any(a <= lo and hi <= b for a, b in right) for lo, hi in left)


def full_compatibility(source, spans, losses, exponents, start):
    """Find a fixed physical vector valid throughout each covered exponent slab."""
    cases = FOLDS["all pressures"]
    rows = []
    remaining = list(reversed(list(pairwise(exponents))))
    while remaining:
        assert process_time() - start < 120, "CPU budget exhausted"
        reciprocal = remaining.pop()
        for s in losses[:-1]:
            weights = constraints(source, cases, (s, s), reciprocal, True, common=True)
            dist = cumulative_graph(weights, spans)
            if dist is None:
                continue
            vector = tuple(b - a for a, b in pairwise(dist[0]))
            assert min(vector) > 0
            for m in reciprocal:
                for case in cases:
                    i, j = spans[case]
                    g = sum(vector[i:j])
                    lo, hi = source[case]
                    assert pressure_product(g, lo, s, m) <= 1 <= pressure_product(g, hi, s, m)
            rows.append((*reciprocal, "covered", s, *vector))
            break
        else:
            lo, hi = reciprocal
            if hi - lo > F(1, 512):
                mid = (lo + hi) / 2
                rows.append((lo, hi, "split", "", "", "", "", ""))
                remaining.extend(((mid, hi), (lo, mid)))
            else:
                rows.append((lo, hi, "uncovered", "", "", "", "", ""))
    return rows

def save_archive(name, buffer, verify):
    path = HERE / f"{name}.csv"
    data = buffer.getvalue().encode()
    if verify:
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)


def show_intervals(intervals, outer):
    return ";".join(f"{show_bound(lo, 1, not outer)},{show_bound(hi, 1, outer)}" for lo, hi in intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check all regenerated report intervals")
    parser.add_argument("--fine", action="store_true", help="Repeat at the frozen fine resolution")
    args = parser.parse_args()
    start = process_time()
    open_sets = [set(ORDER) - set(blocked) for blocked in masks()]
    indices = [[i for i, branch in enumerate(ORDER) if branch in active] for active in open_sets]
    spans = dict(enumerate((min(v), max(v) + 1) for v in indices))
    spans.update({6+i: (i, i+1) for i in range(4)})
    assert all(set(ORDER[slice(*spans[k])]) == active for k, active in enumerate(open_sets))
    data, radius = read_pressures()
    intervals = [((measured - radius) / PRESSURE_SCALE, (measured + radius) / PRESSURE_SCALE)
                 for measured, _ in data]
    assert intervals[3][1] == CAPS[3] and intervals[5][0] > CAPS[5]
    losses, exponents = parameter_edges(intervals, args.fine)
    archived, seen, lps, checks = compute(intervals, spans, losses, exponents)
    buffer = StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("target", "source_verdict", "branch", "sensor_radius", "all_compatible_ambiguous",
                     "accept_out",
                     "reject_out", "accept_in", "reject_in", "full_data_out", "full_data_in",
                     "guaranteed_correct_in", "guaranteed_correct_out", "known_ambiguous_in",
                     "unclassified_out",
                     "correct_width_low", "correct_width_high", "ambiguous_width_low"))
    for target, branch_id, error in product(CAPS, range(len(PROBES)), (F(0), F(1, 100))):
        is_accept = target == 3
        accept_out = dilation(archived["outer", (target, True), branch_id], error)
        reject_out = dilation(archived["outer", (target, False), branch_id], error)
        accept_in = dilation(archived["inner", (target, True), branch_id], error)
        reject_in = dilation(archived["inner", (target, False), branch_id], error)
        full_out = dilation(archived["outer", None, branch_id], error)
        full_in = dilation(archived["inner", None, branch_id], error)
        wrong_out, wrong_in = (reject_out, reject_in) if is_accept else (accept_out, accept_in)
        lower = minus(full_in, wrong_out)
        upper = minus(full_out, wrong_in)
        ambiguous = intersection(full_in, wrong_in)
        all_ambiguous = contained(full_out, wrong_in)
        unclassified = [] if all_ambiguous else minus(full_out, union(lower + ambiguous))
        assert length(lower) <= length(upper)
        fields = (accept_out, reject_out, accept_in, reject_in, full_out, full_in, lower, upper, ambiguous,
                  unclassified)
        interpretation = (True, True, False, False, True, False, False, True, False, True)
        writer.writerow((target, "accept" if is_accept else "reject", PROBES[branch_id][0], error, all_ambiguous,
                         *(show_intervals(v, o) for v, o in zip(fields, interpretation, strict=True)),
                         show_bound(length(lower), 1, False), show_bound(length(upper), 1, True),
                         show_bound(length(ambiguous), 1, False)))
    suffix = "-fine" if args.fine else ""
    save_archive(f"four-channel-conditional-read{suffix}", buffer, args.verify)
    if args.fine:
        rows = full_compatibility(intervals, spans, losses, exponents, start)
        compatibility = StringIO()
        intervals_writer = csv.writer(compatibility, lineterminator="\n")
        intervals_writer.writerow(("reciprocal_lo", "reciprocal_hi", "status", "shared_loss", *(f"g{i}" for i in ORDER)))
        intervals_writer.writerows(rows)
        save_archive("four-channel-continuous-fit", compatibility, args.verify)
        covered = union((lo, hi) for lo, hi, status, *_ in rows if status == "covered")
        uncovered = [(lo, hi) for lo, hi, status, *_ in rows if status == "uncovered"]
        assert length(covered) + length(uncovered) == F(1, 2)
        print(f"Exact compatibility covers {float(200 * length(covered)):.5f}% of reciprocal range "
              f"with {sum(row[2] == 'covered' for row in rows)} fixed-vector witnesses "
              f"and {len(uncovered)} unresolved intervals.")
    seconds = process_time() - start
    assert seconds < 120
    print(f"Full-data witnesses at {len(seen)}/{2 * len(exponents) - 1} sampled reciprocal coordinates, "
          f"range {min(seen)} to {max(seen)}.")
    print(f"{lps} independent LP objective solves and {checks} exact physical endpoint tests.")
    print(f"CPU seconds: {seconds:.3f}")


if __name__ == "__main__":
    main()
