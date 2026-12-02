"""Replay fixed-flow location transfer on Yang's published pressure measurements."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path


HERE = Path(__file__).parent
PREFIX = "yang-fixed-flow"
RADII = (0, 100, 300, 500)
SITES = (15, 50)
CAP_MAX = F(60000)
METHODS = ("direct", "additive", "raw_ratio", "baseline_ratio")


def measurements():
    values = defaultdict(list)
    with (HERE / f"{PREFIX}-measurements.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 14 and all(F(r["flow_setting_us_gpm"]) == F(27, 10) for r in rows)
    nominal, = (int(r["pressure_drop_pa"]) for r in rows if r["series"] == "thesis_empty")
    for row in rows:
        if row["series"] != "thesis_empty":
            assert row["length_in"] == "8"
            values[F(row["diameter_in"]), int(row["location_in"])].append(int(row["pressure_drop_pa"]))
    assert set(values) == {(F(1, 2), x) for x in (15, 22, 35, 37, 50, 58)} | {
        (F(d), x) for d in ("0.34", "0.24") for x in SITES}
    return nominal, values


def hull(values, radius):
    return F(min(values) - radius), F(max(values) + radius)


def fit_slope(low_intercepts, high_intercepts, low=F(0), high=None):
    """Eliminate the common intercept from affine bounds on it."""
    for (a, b), (c, d) in product(low_intercepts, high_intercepts):
        slope, limit = b - d, c - a
        if slope == 0:
            if limit < 0:
                return None
        elif slope > 0:
            endpoint = limit / slope
            high = endpoint if high is None else min(high, endpoint)
        else:
            low = max(low, limit / slope)
    return (low, high) if high is None or low <= high else None


def common_rule(values, nominal, radius, method):
    diameters = sorted({d for d, _ in values})
    intervals = [tuple(hull(values[d, site], radius) for site in SITES) for d in diameters]
    lower = [(y[0], -x[1]) for x, y in intervals]
    upper = [(y[1], -x[0]) for x, y in intervals]
    if method == "additive":
        return fit_slope(lower, upper, F(1), F(1)) is not None
    if method == "raw_ratio":
        return fit_slope([*lower, (F(0), F(0))], [*upper, (F(0), F(0))]) is not None
    p0, p1 = hull([nominal], radius)
    return (fit_slope([*lower, (p0, -p0)], [*upper, (p1, -p1)], F(0), F(1)) is not None
            or fit_slope([*lower, (p1, -p1)], [*upper, (p0, -p0)], F(1)) is not None)


def min_integer_radius(test):
    low, high = -1, 10000
    assert test(high)
    while high - low > 1:
        mid = (low + high) // 2
        if test(mid):
            high = mid
        else:
            low = mid
    assert test(high) and (high == 0 or not test(high-1))
    return high


def consistency(nominal, values):
    for d in sorted({d for d, _ in values}, reverse=True):
        site_values = [v for (diameter, _), v in values.items() if diameter == d]
        gap = max(min(v) for v in site_values) - min(max(v) for v in site_values)
        radius = max(0, (gap + 1) // 2)
        yield f"position_invariant_{float(d):.2f}", radius, max(0, gap)
    for method in METHODS[1:]:
        radius = min_integer_radius(lambda error: common_rule(values, nominal, error, method))
        yield f"common_{method}", radius, ""


def predict(method, source_cal, target_cal, source_held, nominal):
    if method == "direct":
        return source_held
    outcomes = []
    for x, y, h, b in product(source_cal, target_cal, source_held, nominal):
        if method == "additive":
            outcomes.append(h + y - x)
        elif method == "raw_ratio":
            outcomes.append(h*y/x)
        else:
            assert min(x, y, h) > b >= 0
            value = b + (y-b)*(h-b)/(x-b)
            assert value == y+h-x+(y-x)*(h-x)/(x-b)
            outcomes.append(value)
    return min(outcomes), max(outcomes)


def label(interval, cap):
    if interval[1] <= cap:
        return "accept"
    return "reject" if interval[0] > cap else "pending"


def cap_lengths(actual, forecast):
    boundaries = sorted({F(0), CAP_MAX, *(x for x in (*actual, *forecast) if 0 < x < CAP_MAX)})
    lengths = defaultdict(F)
    for a, b in zip(boundaries, boundaries[1:]):
        held, pred = (label(interval, (b+a)/2) for interval in (actual, forecast))
        if "pending" in (held, pred):
            lengths["pending"] += b-a
        elif held == pred:
            lengths["correct"] += b-a
        else:
            lengths[f"false_{pred}"] += b-a
    assert sum(lengths.values()) == CAP_MAX
    return [lengths[k] for k in ("false_accept", "false_reject", "correct", "pending")]


def transfer(nominal, values):
    diameters = sorted({d for d, _ in values}, reverse=True)
    for radius in RADII:
        anchor = hull([nominal], radius)
        for source, target in (SITES, SITES[::-1]):
            for calibration, held in permutations(diameters, 2):
                x, y, h, truth = (hull(values[key], radius) for key in
                                  ((calibration, source), (calibration, target), (held, source), (held, target)))
                for method in METHODS:
                    forecast = predict(method, x, y, h, anchor)
                    lengths = cap_lengths(truth, forecast)
                    yield (radius, source, target, f"{float(calibration):.2f}", f"{float(held):.2f}",
                           method, *[f"{float(s):.6f}" for s in (*truth, *forecast, *lengths)])


def save(suffix, header, records, verify):
    path = HERE / f"{PREFIX}-{suffix}.csv"
    rows = [header, *[tuple(map(str, data)) for data in records]]
    if verify:
        with path.open(newline="") as stream:
            assert rows == [tuple(row) for row in csv.reader(stream)]
    else:
        with path.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
    return len(rows)-1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify the reported thresholds and intervals")
    args = parser.parse_args()
    nominal, values = measurements()
    models = save("consistency", ("condition", "minimum_integer_radius_pa", "raw_interval_gap_pa"),
                  consistency(nominal, values), args.verify)
    cases = save("transfer", ("radius_pa", "source_in", "target_in", "calibration_diameter_in",
                  "held_diameter_in", "rule", "observed_low_pa", "observed_high_pa", "predicted_low_pa",
                  "predicted_high_pa", "false_pass_cap_length_pa", "false_fail_cap_length_pa",
                  "correct_cap_length_pa", "unresolved_cap_length_pa"), transfer(nominal, values), args.verify)
    print(f"Checked {models} compatibility conditions and {cases} held-out transfer cases.")
