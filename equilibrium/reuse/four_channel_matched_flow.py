"""Find pressure decisions that disagree despite an identical full nominal flow."""
import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction as F
from io import StringIO
from itertools import pairwise, product
from math import log1p
from time import process_time

import numpy as np
from scipy.optimize import linprog

from fixed_flow_four_channel import HERE, masks, read_pressures
from four_channel_conditional_read import RATIO_FLOOR, conductance_round
from four_channel_shared_loss import CAPS, FOLDS, ORDER, PRESSURE_SCALE, cumulative_graph, extremal_candidates


@dataclass(frozen=True)
class Law:
    loss: F
    reciprocal: F
    bounds: tuple


def weight_power(pressure, nominal, s, m):
    return conductance_round((pressure - s) / (nominal - s), m)


def model(interv, cases, nominal, loss, m, target, truth, spans):
    bounds = [(F(0), F(1))] * len(interv)
    bounds[0] = (F(1), F(1))
    for case in cases[1:]:
        pressure_lo, pressure_hi = interv[case]
        lo = weight_power(pressure_hi, nominal, loss, m)[1]
        hi = weight_power(pressure_lo, nominal, loss, m)[0]
        bounds[case] = (lo, hi)
    cap = CAPS[target]
    cap_lo, cap_hi = weight_power(cap, nominal, loss, m)
    lo, hi = bounds[target]
    if (target == 3) == truth:
        # Keep both archived sides strictly away from the cap.
        lo = max(lo, cap_hi + RATIO_FLOOR)
    else:
        hi = min(hi, cap_lo - RATIO_FLOOR)
    bounds[target] = lo, hi
    if min(hi - lo for lo, hi in bounds) < 0 or graph(bounds, spans) is None:
        return None
    return Law(loss, m, tuple(bounds))


def graph(bounds, spans):
    weights = dict(enumerate(bounds))
    weights.update({6 + i: (RATIO_FLOOR, None) for i in range(4)})
    return cumulative_graph(weights, spans)


def test_pressure(vector, span, pressure, nominal, law):
    i, j = span
    total = sum(vector[i:j])
    return total**law.reciprocal.denominator * ((pressure - law.loss)/(nominal - law.loss))**law.reciprocal.numerator


def float_pressure(vector, span, nominal, law):
    i, j = span
    return (float(law.loss) + float(nominal-law.loss)*float(sum(vector[i:j]))**(-1/float(law.reciprocal))) * PRESSURE_SCALE


def verify_pair(pair, vectors, bounds, spans, intervals, nominal, target, folds):
    objective = np.zeros(4)
    rows, rhs = [], []
    for k, (lower, upper) in enumerate(bounds):
        i, j = spans[k]
        mask = np.array([int(i <= col < j) for col in range(4)])
        rows.extend((mask, -mask))
        rhs.extend((float(upper), -float(lower)))
    result = linprog(objective, A_ub=rows, b_ub=rhs, A_eq=[[1, 1, 1, 1]],
                     b_eq=[1], bounds=(float(RATIO_FLOOR), None), method="highs")
    assert result.success, result.message
    for vector in vectors:
        assert min(vector) > 0 and sum(vector) == 1
        for law, cases, truth in zip(pair, folds, (True, False), strict=True):
            for case in cases:
                lo, hi = intervals[case]
                assert test_pressure(vector, spans[case], lo, nominal, law) <= 1
                assert test_pressure(vector, spans[case], hi, nominal, law) >= 1
            on_cap = test_pressure(vector, spans[target], CAPS[target], nominal, law)
            assert (on_cap > 1 if ((target == 3) == truth) else on_cap < 1)


def matched_vectors(first, second, spans):
    bounds = [(max(a, b), min(c, d)) for (a, c), (b, d) in zip(first.bounds, second.bounds, strict=True)]
    if any(lo > hi for lo, hi in bounds):
        return None
    dist = graph(bounds, spans)
    if dist is None:
        return None
    vectors = tuple(dict.fromkeys(extremal_candidates(dist)))[:2]
    if len(vectors) == 2:
        middle = tuple((a + b) / 2 for a, b in zip(*vectors, strict=True))
        vectors = (*vectors, middle)
    return ((first, second), vectors, bounds) if vectors else None


def first_pair(reference, opposing, spans, condition):
    lows = np.array([[float(lo) for lo, _ in law.bounds] for law in opposing])
    highs = np.array([[float(hi) for _, hi in law.bounds] for law in opposing])
    for first in reference:
        first_lo, first_hi = (np.array([float(bound) for bound in values])
                              for values in zip(*first.bounds, strict=True))
        overlaps = np.all((lows <= first_hi + 1e-12) & (highs >= first_lo - 1e-12), axis=1)
        for index in np.flatnonzero(overlaps):
            second = opposing[index]
            if condition == "same exponent" and first.reciprocal != second.reciprocal:
                continue
            if condition == "same loss" and first.loss != second.loss:
                continue
            pair = matched_vectors(first, second, spans)
            if pair:
                return pair
    return None


def fine_pair(reference, spans, intervals, nominal, cases, target, condition):
    direction = -1 if target == 3 else 1
    tested = 0
    for first in reference:
        for multiplier in (1, 2, 4, 8):
            if condition == "fine same exponent":
                loss = first.loss + direction * F(multiplier, PRESSURE_SCALE)
                reciprocal = first.reciprocal
            else:
                loss = first.loss
                reciprocal = first.reciprocal + direction * F(multiplier, 512)
            if not (0 <= loss < nominal and F(1, 2) <= reciprocal <= 1):
                continue
            tested += 1
            second = model(intervals, cases, nominal, loss, reciprocal, target, False, spans)
            if second is not None:
                pair = matched_vectors(first, second, spans)
                if pair:
                    return pair, tested
    return None, tested


def common_loss_check(intervals, nominal):
    """Exclude matched-flow opposition at case 5 with identical shared loss."""
    a, b = (p - nominal for p in intervals[4])
    c, d = CAPS[5] - nominal, intervals[5][0] - nominal
    cutoff = F(1, 100)
    assert 0 < a < b < c < d
    # For residual head t <= cutoff these two factor bounds multiply to > 1.
    assert (d / c)**2 > (b / a)**3
    assert (1 + b / cutoff)**3 > (1 + d / cutoff)**2
    points = [F(i, PRESSURE_SCALE) for i in range(10, int(nominal * PRESSURE_SCALE) + 1)]
    points.append(nominal)
    buffer = StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("remaining_head_lo", "remaining_head_hi", "method", "separator"))
    writer.writerow((0, cutoff, "analytic factor bounds", ""))
    for lo, hi in pairwise(points):
        upper = log1p(float(c / lo)) / log1p(float(d / lo))
        lower = log1p(float(a / hi)) / log1p(float(b / hi))
        # A floating calculation proposes a separator. The integer powers verify it exactly.
        sep = F(round(4096 * (upper + lower) / 2), 4096)
        assert (1 + c / lo)**sep.denominator < (1 + d / lo)**sep.numerator, (lo, hi)
        assert (1 + a / hi)**sep.denominator > (1 + b / hi)**sep.numerator, (lo, hi)
        writer.writerow((lo, hi, "integer power separator", sep))
    print(f"Identical shared loss excluded for case 5 at all losses by {len(points) - 1} exact bins and a tail bound.")
    return buffer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = process_time()
    data, radius = read_pressures()
    nominal = data[0][0] / PRESSURE_SCALE
    intervals = [((measured - radius) / PRESSURE_SCALE, (measured + radius) / PRESSURE_SCALE)
                 for measured, _ in data]
    intervals[0] = nominal, nominal
    assert intervals[3][1] == CAPS[3] and intervals[5][0] > CAPS[5]
    open_sets = [set(ORDER) - set(blocked) for blocked in masks()]
    ranges = [[i for i, branch in enumerate(ORDER) if branch in active] for active in open_sets]
    spans = {idx: (min(v), max(v)+1) for idx, v in enumerate(ranges)}
    assert all(set(ORDER[slice(*spans[k])]) == active for k, active in enumerate(open_sets))
    spans.update({6+i: (i, i+1) for i in range(4)})
    parameters = [(F(s, PRESSURE_SCALE), F(i, 32))
                  for i, s in product(range(16, 33), range(0, int(nominal * PRESSURE_SCALE), 10))]
    buffer, summary = StringIO(), StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    short = csv.writer(summary, lineterminator="\n")
    writer.writerow(("target", "restriction", "shared_vector", "role", "loss_normalized",
                     "reciprocal_exponent", "exact_nominal", *(f"share_{j}" for j in ORDER),
                     *(f"pressure_{k}_mbar" for k in range(6))))
    short.writerow(("target", "restriction", "full_data_candidates", "opposing_grid_candidates", "fine_points_tested", "verified_shared_vectors"))
    comparisons = checked_vectors = 0
    for target, fold in ((3, "buy case 5"), (5, "buy case 3")):
        folds = FOLDS["all pressures"], FOLDS[fold]
        candidates = []
        for truth, cases in zip((True, False), folds, strict=True):
            laws = (model(intervals, cases, nominal, loss, m, target, truth, spans) for loss, m in parameters)
            candidates.append(tuple(law for law in laws if law is not None))
        for condition in ("free", "same exponent", "same loss", "fine same exponent", "fine same loss"):
            assert process_time() - start < 120, "budget exhausted"
            fine_tests = 0
            if condition.startswith("fine"):
                pair, fine_tests = fine_pair(candidates[0], spans, intervals, nominal, folds[1], target, condition)
            else:
                pair = first_pair(*candidates, spans, condition)
            short.writerow((target, condition, *(len(a) for a in candidates), fine_tests, len(pair[1]) if pair else 0))
            if pair is None:
                print(f"target {target}, {condition}: no matched point pair")
                continue
            laws, vectors, bounds = pair
            verify_pair(laws, vectors, bounds, spans, intervals, nominal, target, folds)
            comparisons += 1
            checked_vectors += len(vectors)
            for index, vector in enumerate(vectors, 1):
                outcomes = []
                for law, role in zip(laws, ("all six", "opposing"), strict=True):
                    predictions = [float_pressure(vector, spans[k], nominal, law) for k in range(6)]
                    outcomes.append(predictions[target])
                    writer.writerow((target, condition, index, role, law.loss, law.reciprocal, nominal, *vector,
                                     *(f"{v:.8f}" for v in predictions)))
                print(f"target {target}, {condition}, vector {index}: {outcomes[0]:.4f} vs {outcomes[1]:.4f} mbar")
    same_exp_lower = nominal + ((intervals[3][0] - nominal) / (intervals[3][1] - nominal)) * (intervals[5][0] - nominal)
    assert same_exp_lower > CAPS[5]
    print(f"Analytic same-exponent lower bound for case 5: {float(same_exp_lower * PRESSURE_SCALE):.6f} mbar.")
    same_loss = common_loss_check(intervals, nominal)
    for stem, content in (("matched-flow", buffer), ("matched-flow-summary", summary), ("same-loss-certificate", same_loss)):
        path = HERE / f"four-channel-{stem}.csv"
        payload = content.getvalue().encode()
        if args.verify:
            assert path.read_bytes() == payload
        else:
            path.write_bytes(payload)
    elapsed = process_time() - start
    assert elapsed < 120
    print(f"{len(parameters)} law points, {comparisons} independent joint LPs, {checked_vectors} exact shared vectors, "
          f"{elapsed:.3f} CPU seconds.")


if __name__ == "__main__":
    main()
