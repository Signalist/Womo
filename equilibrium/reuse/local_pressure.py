"""Verify the local pressure information from a single throttle."""

import argparse
import csv
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import numpy as np

from pooled_throttle import REFERENCE_ERROR, ROOT, fixed_flow, fixed_head, matching, pressure, write


SIZES = (4, 8, 16, 32, 64)
ACTUATION = tuple(map(Fraction, ("0", ".01", ".10", ".50")))
OFFSET = tuple(map(Fraction, ("0", ".005", ".01", ".02")))
CALIBRATION_CAP = Fraction("1.08")
COMMAND = Fraction(1, 2)


def head(n, transfer, weakening):
    diagonal = Fraction(4, 15) + Fraction(1, 6*n)
    divisor = 1 - weakening * (diagonal + Fraction(1, 2*n))
    return (1 - weakening * (diagonal + transfer)) / (2 * divisor)


def mate_heads(n, weakening):
    background = Fraction(1, 6*n)
    return head(n, background+Fraction(1, 15), weakening), head(n, background, weakening)


def local_intervals(n, actuation, offset):
    low, high = COMMAND * (1-actuation), COMMAND * (1+actuation)
    ends = [mate_heads(n, d) for d in (low, high)]
    mate_high = max(pair[0] for pair in ends)
    other_low = min(pair[1] for pair in ends)
    absolute_gap = (1-REFERENCE_ERROR)*other_low - (1+REFERENCE_ERROR)*mate_high - 2*offset
    absolute_limit = (other_low-mate_high-2*offset) / (other_low+mate_high)
    separation = [other-mate for mate, other in ends]
    differential_gap = min(gap-REFERENCE_ERROR*(mate+other)
                           for gap, (mate, other) in zip(separation, ends, strict=True))
    differential_limit = min(gap/(mate+other)
                             for gap, (mate, other) in zip(separation, ends, strict=True))
    assert separation[0] <= separation[1]
    false_side = 2 * max(pair[1] for pair in ends)
    reference_gap = min(gap - REFERENCE_ERROR*(mate+other+false_side)
                        for gap, (mate, other) in zip(separation, ends, strict=True))
    reference_limit = min(gap/(mate+other+false_side)
                          for gap, (mate, other) in zip(separation, ends, strict=True))
    return (pressure(n, 1, 0, high), absolute_gap, absolute_limit, differential_gap,
            differential_limit, separation[0], reference_gap, reference_limit)


def verify():
    rows = []
    for n in SIZES:
        m = n//4
        choices = list(product((0,1), repeat=m)) if n <= 16 else [
            (0,)*m, (1,)*m, tuple(i%2 for i in range(m)),
        ]
        checks = 0
        nominal = np.full(n, 0.5)
        for bits in choices:
            mates = matching(bits)
            baseline, source = fixed_flow(n, mates, (), 0, return_heads=True)
            np.testing.assert_allclose(baseline, nominal, rtol=0, atol=1e-12)
            np.testing.assert_allclose(source, 1.0, rtol=0, atol=1e-12)
            for active in range(n):
                other = next(j if i == active else i for i, j in mates if active in (i, j))
                background = Fraction(1, 6*n)
                weights = [background]*n
                weights[active] += Fraction(4, 15)
                weights[other] += Fraction(1, 15)
                for d in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
                    observed = np.array([float(head(n, z, d)) for z in weights])
                    check_source = float(pressure(n, 1, 0, d))
                    for solve in (fixed_head, fixed_flow):
                        heads, source = solve(n, mates, (active,), float(d), return_heads=True)
                        np.testing.assert_allclose(heads, observed, rtol=1e-12, atol=1e-12)
                        np.testing.assert_allclose(source, check_source, rtol=1e-12, atol=1e-12)
                        if n >= 8:
                            assert heads[other] < 0.5
                            out = [j for j in range(n) if j not in (active, other)]
                            assert min(heads[out]) > 0.5
                        checks += 1
        rows.append((n, len(choices), checks))
    return rows


def external_intervals():
    gauges = {}
    with (ROOT / "reactor-blockage-pressure.csv").open() as source:
        for row in csv.DictReader(source):
            values = Fraction(row["measured_lo"]), Fraction(row["measured_hi"])
            gauges.setdefault(int(row["blocked_reactor"]), {})[row["port"]] = values
    boxes = {}
    for mode in ("A", "B", "A-minus-B"):
        if mode == "A-minus-B":
            boxes[mode] = {k: (r["A"][0]-r["B"][1], r["A"][1]-r["B"][0]) for k, r in gauges.items()}
        else:
            boxes[mode] = {k: r[mode] for k, r in gauges.items()}
    assert set(gauges) == set(range(1, 6))
    differences = boxes["A-minus-B"]
    assert max(differences[i][1] for i in (1,2)) < 0 < min(differences[i][0] for i in (4,5))
    return boxes


def external_report(output):
    rows, limits = [], []
    for mode, intervals in external_intervals().items():
        rows.extend((mode, i, lo, hi) for i, (lo, hi) in intervals.items())
        gap, i, j = min((max(a[0]-b[1],b[0]-a[1]), i, j)
                        for (i, a), (j, b) in combinations(intervals.items(), 2))
        measurements = 2 if mode == "A-minus-B" else 1
        limits.append((mode, gap, i, j, max(0, gap)/(2*measurements),
                       "cancels" if measurements == 2 else max(0, gap)/2))
    write(output / "local-pressure-reactor-intervals.csv", "readout blocked_reactor lower_kpa upper_kpa", rows)
    write(output / "local-pressure-reactor-separation.csv", "readout minimum_gap_kpa reactor_a reactor_b "
          "extra_per_gauge_error_threshold_kpa common_offset_threshold_kpa", limits)


def run(output):
    verification = verify()
    write(output / "local-pressure-verification.csv", "ports model_worlds independent_probe_solves", verification)
    total = sum(record[2] for record in verification)
    print(f"Independent pressure solves: {total}")
    rows = []
    for n, a, b in product(SIZES, ACTUATION, OFFSET):
        (source, abs_gap, abs_limit, diff_gap, diff_limit, differential,
         ref_gap, ref_limit) = local_intervals(n, a, b)
        reference = (ref_gap, int(source <= CALIBRATION_CAP and ref_gap > 0), ref_limit) if n > 4 else ("", "", "")
        safe = source <= CALIBRATION_CAP
        rows.append((n, a, b, source, int(safe), abs_gap, int(safe and abs_gap > 0), abs_limit,
                     diff_gap, int(safe and diff_gap > 0), diff_limit, differential, *reference))
    write(output / "local-pressure-grid.csv", "ports actuation_error common_offset worst_source within_cap "
          "one_tap_report_gap one_tap_guarantee one_tap_relative_error_limit "
          "contrast_sign_margin contrast_guarantee contrast_relative_error_limit minimum_true_contrast "
          "reference_report_gap reference_guarantee reference_relative_error_limit", rows)
    external_report(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    run(parser.parse_args().output)
