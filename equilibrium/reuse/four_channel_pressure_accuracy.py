"""Calibrate two blocked pressure reads and verify single-read limits on the source device."""
import argparse
import csv
from collections import defaultdict
from fractions import Fraction as F
from io import StringIO
from itertools import combinations
from time import process_time

from fixed_flow_four_channel import HERE, masks, read_pressures
from four_channel_conditional_read import conductance_round
from four_channel_matched_flow import Law, float_pressure, graph, model, verify_pair
from four_channel_shared_loss import CAPS, FOLDS, ORDER, PRESSURE_SCALE, extremal_candidates, gap_bounds


ERROR_TICKS = PRESSURE_SCALE * 100
ANCHORS = (1, 2, 3, 4)
OPPOSING_EXPONENTS = (F(3, 2), F(5, 3), F(7, 4), F(16, 9), F(9, 5), F(11, 6), F(15, 8), F(31, 16))


def ceil_grid(x, resolution):
    scaled = x * resolution
    return F(-(-scaled.numerator // scaled.denominator), resolution)


def save(name, fields, rows, verify):
    contents = StringIO()
    writer = csv.writer(contents, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows(rows)
    path = HERE / f"four-channel-{name}.csv"
    payload = contents.getvalue().encode()
    if verify:
        assert path.read_bytes() == payload
    else:
        path.write_bytes(payload)


def chart_pairs():
    path = HERE / "four-channel-matched-flow.csv"
    pairs = defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = int(row["target"]), row["restriction"], int(row["shared_vector"])
            vector = tuple(F(row[f"share_{branch}"]) for branch in ORDER)
            law = Law(F(row["loss_normalized"]), F(row["reciprocal_exponent"]), ())
            pairs[key][row["role"]] = vector, law
    for key, pair in pairs.items():
        assert set(pair) == {"all six", "opposing"}
        first, second = pair["all six"], pair["opposing"]
        assert first[0] == second[0]
        yield key, first[0], first[1], second[1]


def law_pressure_bounds(vector, span, nominal, law):
    start, end = span
    values = conductance_round(sum(vector[start:end]), 1 / law.reciprocal)
    return tuple(law.loss + (nominal - law.loss) * v for v in values)


def example_radius(anchors, spans, nominal, pairs):
    results = []
    for key, vector, first, second in pairs:
        if key[0] != 5:
            continue
        gaps = []
        for anchor in anchors:
            a, b = law_pressure_bounds(vector, spans[anchor], nominal, first)
            c, d = law_pressure_bounds(vector, spans[anchor], nominal, second)
            gaps.append(max(b - c, d - a))
        results.append((max(gaps) / 2, key[-1]))
    return min(results)


def precise_pair_rows(intervals, p0, spans, pairs):
    lower_target = intervals[5][0] - p0
    opp_target = CAPS[5] - p0
    # Case 4 pressure increments order the two exponents for every matched vector.
    assert lower_target / (intervals[4][1] - p0) > opp_target / (intervals[4][0] - p0)
    rows = []
    for near, far in combinations(ANCHORS, 2):
        # The order is chart-derived, not the numerical mask label.
        j, i = sorted((near, far), key=lambda k: intervals[k][0])
        if intervals[i][0] <= intervals[j][1]:
            rows.append((i, j, "overlapping chart intervals", "", "", "", "", ""))
            continue
        d_i, d_j = intervals[i][0] - p0, intervals[j][0] - p0
        k = ceil_grid((intervals[5][1] - intervals[j][1]) / (intervals[i][0] - intervals[j][1]), 64)
        p, q = k.numerator, k.denominator
        rhs = (lower_target / opp_target)**q

        def safe(ticks):
            e2 = 2 * F(ticks, ERROR_TICKS)
            return (1 + e2 / d_i)**p * (1 + e2 / d_j)**(p-q) < rhs

        witness, index = example_radius((i, j), spans, p0, pairs)
        lo, hi = 0, int(ceil_grid(witness, ERROR_TICKS) * ERROR_TICKS)
        assert safe(0) and not safe(hi)
        while hi - lo > 1:
            middle = (lo + hi) // 2
            if safe(middle):
                lo = middle
            else:
                hi = middle
        assert safe(lo) and not safe(lo + 1)
        rows.append((i, j, "proved", k, f"{1000 * float(F(lo, ERROR_TICKS)):.2f}",
                     f"{1000 * float(ceil_grid(witness, ERROR_TICKS)):.2f}",
                     f"{1000 * float(witness):.8f}", index))
    return rows


def lower_cap_limits(intervals, spans, p0, pairs):
    key, vector, first, second = next(row for row in pairs if row[0] == (3, "fine same exponent", 3))
    assert key == (3, "fine same exponent", 3) and first.reciprocal == second.reciprocal == F(1, 2)
    factors = [sum(vector[a:b])**(-2) - 1 for a, b in (spans[k] for k in range(6))]
    crossing = p0 - (CAPS[3] - p0) / factors[3]
    assert min(first.loss, second.loss) < crossing < max(first.loss, second.loss)
    anchors = (1, 2, 4, 5)
    pressures = {case: p0 + (p0 - crossing)*factors[case] for case in anchors}
    guards = [crossing, p0 - crossing, (CAPS[3]-intervals[3][0]) / factors[3]]
    for case, value in pressures.items():
        lo, hi = intervals[case]
        assert lo < value < hi
        guards += [(value-lo)/factors[case], (hi-value)/factors[case]]
    max_factor = max(factors[k] for k in anchors)
    radius = min(guards)
    rows = []
    for sensor_error_mbar in (F(1), F(1, 100), F(1, 10000), F(1, 1000000)):
        shift = min(radius, sensor_error_mbar / PRESSURE_SCALE / max_factor) / 2
        acceptable = p0 + (p0 - crossing - shift)*factors[3]
        unacceptable = p0 + (p0 - crossing + shift)*factors[3]
        assert intervals[3][0] <= acceptable < CAPS[3] < unacceptable
        for case, value in pressures.items():
            assert shift * factors[case] < sensor_error_mbar / PRESSURE_SCALE
            assert intervals[case][0] <= value - shift*factors[case] <= value + shift*factors[case] <= intervals[case][1]
        rows.append((sensor_error_mbar, crossing, shift, acceptable, unacceptable,
                     *(pressures[k] for k in anchors)))
    return rows


def common_vector(bounds, spans):
    closed = graph(bounds, spans)
    if closed is None:
        return None
    vertices = extremal_candidates(closed)
    return vertices[0] if vertices else None


def could_overlap(true_ranges, intervals, p0, s, n):
    """Fast pruning for the finite witness search, followed by exact verification."""
    for case in (*ANCHORS, 5):
        x, y = true_ranges[case]
        if y == 0:
            return False
        minimum = float(s) + float(p0-s) * float(y)**(-float(n))
        maximum = float(s) + float(p0-s) * float(x)**(-float(n)) if x > 0 else float("inf")
        lo, hi = intervals[case] if case != 5 else (F(0), CAPS[5])
        if minimum > float(hi) + 1e-10 or maximum < float(lo) - 1e-10:
            return False
    return True


def equal_anchor_witness(anchor, candidates, intervals, nominal, spans, start):
    folds = FOLDS["all pressures"], FOLDS["buy case 3"]
    trials = 0
    for first, ranges in candidates:
        assert process_time() - start < 120, "budget exhausted"
        lo, hi = ranges[anchor]
        for opponent in OPPOSING_EXPONENTS:
            base_order = opponent.denominator
            for k in range(17):
                trial = (lo * (16 - k) + hi * k) / 16
                base = F(round(1_000_000 * float(trial)**(1 / base_order)), 1_000_000)
                observed_share = base**base_order
                if not lo <= observed_share <= hi:
                    continue
                trials += 1
                first_factor = base ** (-2 * base_order) - 1
                second_factor = base ** (-opponent.numerator) - 1
                s = nominal - (nominal - first.loss) * first_factor / second_factor
                if s < 0 or not could_overlap(ranges, intervals, nominal, s, opponent):
                    continue
                second = model(intervals, folds[1], nominal, s, 1/opponent, 5, False, spans)
                if second is None:
                    continue
                bounds = [(max(a, b), min(c, d)) for (a, c), (b, d) in zip(first.bounds, second.bounds, strict=True)]
                if not bounds[anchor][0] <= observed_share <= bounds[anchor][1]:
                    continue
                bounds[anchor] = (observed_share, observed_share)
                if any(low > high for low, high in bounds):
                    continue
                vector = common_vector(bounds, spans)
                if vector is None:
                    continue
                a, b = spans[anchor]
                assert sum(vector[a:b]) == observed_share
                exact = nominal + (nominal - first.loss)*first_factor
                assert exact == nominal + (nominal - second.loss)*second_factor
                verify_pair((first, second), (vector,), bounds, spans, intervals, nominal, 5, folds)
                return (anchor, trials, exact, observed_share, first, second, vector)
    return (anchor, trials, None, None, None, None, None)


def pressure_increments(vector, spans, reciprocal):
    return tuple((lo - 1, hi - 1) for lo, hi in
                 (conductance_round(sum(vector[a:b]), 1 / reciprocal)
                  for a, b in (spans[k] for k in range(1, 6))))


def adaptive_witness(candidates, pairs, intervals, nominal, spans, start):
    trials = 0
    nominal_states = [(vector, first) for key, vector, first, _ in pairs if key[0] == 5]
    for first, _ in candidates:
        states = extremal_candidates(graph(first.bounds, spans))
        centre = tuple(sum(entries) / len(states) for entries in zip(*states, strict=True))
        midpoints = [tuple((a+b)/2 for a, b in zip(x, y, strict=True)) for x, y in combinations(states, 2)]
        nominal_states.extend((vector, first) for vector in (*states, centre, *midpoints))
    for vector, truth in nominal_states:
        assert process_time() - start < 120, "budget exhausted"
        trials += 1
        weights = [sum(vector[a:b]) for a, b in (spans[k] for k in range(1, 6))]
        exact_pressures = [nominal + (nominal-truth.loss) * (w**(-2)-1) for w in weights]
        assert all(lo <= p <= hi for (lo, hi), p in zip(intervals[1:], exact_pressures, strict=True))
        floats = [tuple(float(w)**(-float(n))-1 for w in weights) for n in
                  (1+F(k, 128) for k in range(128))]
        rows = []
        for anchor in ANCHORS:
            reference = exact_pressures[anchor-1] - nominal
            for index, transformed in enumerate(floats):
                t = float(reference) / transformed[anchor-1]
                if not 0 < t <= float(nominal):
                    continue
                pressures = [float(nominal) + t*v for v in transformed]
                if pressures[4] > float(CAPS[5]) or any(not float(lo) <= p <= float(hi) for
                                                       (lo, hi), p in zip(intervals[1:5], pressures[:4], strict=True)):
                    continue
                n = 1 + F(index, 128)
                increments = pressure_increments(vector, spans, 1/n)
                lo, hi = increments[anchor-1]
                scale_lo, scale_hi = reference / hi, reference / lo
                if not 0 < scale_lo <= scale_hi <= nominal:
                    continue
                estimates = [(nominal + scale_lo*a, nominal + scale_hi*b) for a, b in increments]
                if estimates[4][1] >= CAPS[5] or any(not alo <= blo <= bhi <= ahi for
                                                    (alo, ahi), (blo, bhi) in zip(intervals[1:5], estimates[:4], strict=True)):
                    continue
                assert estimates[anchor-1][0] <= exact_pressures[anchor-1] <= estimates[anchor-1][1]
                # The chosen blocked pressure is symbolically equal by the definition of the loss.
                rows.append((anchor, trials, truth.loss, n, nominal-scale_hi, nominal-scale_lo,
                             *vector, exact_pressures[anchor-1], exact_pressures[4], *estimates[4]))
                break
            else:
                break
        if len(rows) == len(ANCHORS):
            return rows, trials
    return [], trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = process_time()
    data, radius = read_pressures()
    nominal = data[0][0] / PRESSURE_SCALE
    intervals = [((p-radius)/PRESSURE_SCALE, (p+radius)/PRESSURE_SCALE) for p, _ in data]
    intervals[0] = nominal, nominal
    active = [set(ORDER) - set(blocked) for blocked in masks()]
    positions = [[i for i, branch in enumerate(ORDER) if branch in group] for group in active]
    spans = {i: (min(seq), max(seq)+1) for i, seq in enumerate(positions)}
    assert all(set(ORDER[slice(*spans[i])]) == group for i, group in enumerate(active))
    spans.update({6+i: (i, i+1) for i in range(4)})
    pairs = tuple(chart_pairs())
    margins = precise_pair_rows(intervals, nominal, spans, pairs)
    low = lower_cap_limits(intervals, spans, nominal, pairs)
    candidates = []
    for k in range(0, int(nominal * PRESSURE_SCALE), 5):
        first = model(intervals, FOLDS["all pressures"], nominal, F(k, PRESSURE_SCALE),
                      F(1, 2), 5, True, spans)
        if first is not None:
            closed = graph(first.bounds, spans)
            candidates.append((first, {i: gap_bounds(closed, spans[i]) for i in (*ANCHORS, 5)}))
    single = []
    for anchor in ANCHORS:
        idx, trials, exact, weight, first, second, vector = equal_anchor_witness(anchor, candidates, intervals,
                                                                                nominal, spans, start)
        if exact is None:
            single.append((idx, trials, "unresolved", "", "", "", "", "", "", "", "", "", ""))
            continue
        single.append((idx, trials, "witness", exact, weight, first.loss, second.loss,
                       second.reciprocal, *vector, f"{float_pressure(vector, spans[5], nominal, first):.8f}",
                       f"{float_pressure(vector, spans[5], nominal, second):.8f}"))
    save("pressure-accuracy-pairs", ("higher_calibration_case", "lower_calibration_case", "status",
                                   "sensitivity_upper", "certified_safe_radius_mbar",
                                   "witness_failure_radius_rounded_up_mbar", "witness_unrounded_bound_mbar",
                                   "witness_vector"), margins, args.verify)
    save("pressure-accuracy-low-cap", ("sensor_radius_mbar", "crossing_loss_normalized", "loss_shift_normalized",
                                     "accept_pressure_normalized", "reject_pressure_normalized",
                                     "shared_report_1", "shared_report_2", "shared_report_4", "shared_report_5"),
         low, args.verify)
    save("pressure-accuracy-single", ("mask", "candidate_shares_tested", "status", "exact_pressure_normalized",
                                    "nominal_open_fraction", "true_loss_normalized", "wrong_loss_normalized",
                                    "wrong_reciprocal", *(f"share_{i}" for i in ORDER),
                                    "true_case5_mbar", "wrong_case5_mbar"), single, args.verify)
    adaptive, trials = adaptive_witness(candidates, pairs, intervals, nominal, spans, start)
    save("pressure-accuracy-adaptive", ("mask", "true_states_tried", "true_loss_normalized", "opposing_exponent",
                                      "opposing_loss_lower", "opposing_loss_upper",
                                      *(f"share_{j}" for j in ORDER), "exact_shared_report_normalized",
                                      "true_case5_normalized", "opp_case5_lower", "opp_case5_upper"),
         adaptive, args.verify)
    print(f"Adaptive case: {len(adaptive)} exact anchor equalities after {trials} true-state trials.")
    for row in margins:
        print("pair", *row[:7])
    for row in single:
        print(f"single case {row[0]} after {row[1]} trials: {row[2]} {row[-2]} {row[-1]}")
    elapsed = process_time() - start
    assert elapsed < 120
    print(f"{len(candidates)} feasible true laws at exponent two. CPU seconds: {elapsed:.3f}.")


if __name__ == "__main__":
    main()
