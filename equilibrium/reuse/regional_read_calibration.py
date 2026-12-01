"""Verify one-read pressure decisions with interval strengths and sensor radii."""
import argparse
import csv
from fractions import Fraction as F
from io import StringIO
from itertools import product
from random import Random
from time import process_time

import numpy as np
from scipy.optimize import linprog

from regional_unequal_blockage import BETA, FOOTPRINTS, HERE, PRESSURE_CAP, footprint_ratios


HIT_CAP = (1 - 1 / PRESSURE_CAP) / BETA
ACCEPT, REJECT, AMBIGUOUS = "accept", "reject", "unresolved"


def thresholds(q, cross, isolated):
    """Cutoffs for a sure pass and a possible pass, in nominal-flow shares."""
    j_lower, j_upper = (HIT_CAP * BETA / value for value in cross)
    lo = max(0, 1 - q - HIT_CAP * BETA / isolated[0])
    if HIT_CAP * BETA / isolated[1] < 1 - q:
        return None, None, j_lower - lo
    c_pass = j_upper - (1 - q)
    return q - c_pass, c_pass, j_lower - lo


def report_decision(q, read, lower, upper, cutoffs):
    assert 0 <= lower <= upper <= q
    a_pass, c_pass, c_possible = cutoffs
    if read == 0:
        return ACCEPT if a_pass is not None and lower >= a_pass else AMBIGUOUS
    if c_pass is not None and upper <= c_pass:
        return ACCEPT
    return REJECT if lower > c_possible else AMBIGUOUS


def independent_decision(q, read, lower, upper, cross, isolated):
    """Compute opposite pressure extrema directly from the full geometric catalogue."""
    masks_low, masks_high = [
        np.array(FOOTPRINTS, dtype=float) * np.array(footprint_ratios(g / BETA, a / BETA))[:, None]
        for a, g in zip(cross, isolated, strict=True)
    ]
    conservation = [[1, 1, 1, 0, 0], [0, 0, 0, 1, 1]]
    groups = [float(q), float(1 - q)]
    bounds = [(0, None)] * 5
    bounds[read] = (float(lower), float(upper))
    result = linprog([0, 0, 0, 0, 0, 1], A_ub=np.column_stack((masks_low, -np.ones(len(masks_low)))),
                     b_ub=np.zeros(len(masks_low)), A_eq=[row + [0] for row in conservation],
                     b_eq=groups, bounds=bounds + [(0, None)], method="highs")
    assert result.success, result.message
    if result.fun > float(HIT_CAP) + 1e-9:
        return REJECT, 1
    maxima = []
    for mask in masks_high:
        result = linprog(-mask, A_eq=conservation, b_eq=groups, bounds=bounds, method="highs")
        assert result.success, result.message
        maxima.append(-result.fun)
    return (ACCEPT if max(maxima) <= float(HIT_CAP) + 1e-9 else AMBIGUOUS), 1 + len(maxima)


def stable_decision(q, read, true, radius, cutoffs):
    # The union over all reports compatible with this true share has radius twice the sensor radius.
    return report_decision(q, read, max(0, true - 2 * radius), min(q, true + 2 * radius), cutoffs)


def comparison(q, radius_a, radius_c, cutoffs):
    a_pass, c_pass, c_possible = cutoffs
    active = a_pass is not None and 0 < a_pass <= q
    stable_dominance = not active or a_pass + 2 * radius_a > q or radius_a >= radius_c
    transcript_dominance = not active or radius_c == 0

    def cdf(t):
        clipped = max(0, min(t, q))
        return 1 - (1 - clipped / q) ** 2

    fallback_a = F(1)
    pass_c = F(0)
    if a_pass is not None:
        fallback_a = 0 if a_pass <= 0 else cdf(a_pass + 2 * radius_a)
        pass_c = 1 if c_pass >= q else cdf(c_pass - 2 * radius_c)
    reject_c = 1 - cdf(c_possible + 2 * radius_c)
    fallback_c = 1 - pass_c - reject_c
    # Fraction of nominal splits that read 0 resolves for all reports but read 2 does not.
    length = max(0, c_pass - 2 * radius_a - max(0, c_pass - 2 * radius_c)) if active else 0
    stable_loss = (F(length) / q) ** 2
    transcript_loss = (min(c_pass, 2 * radius_c) / q) ** 2 if active else F(0)
    return stable_dominance, transcript_dominance, fallback_a, fallback_c, stable_loss, transcript_loss


def check_transcript(q, read, report, radius, cutoffs, cross, isolated):
    lower, upper = max(0, report - radius), min(q, report + radius)
    expected = report_decision(q, read, lower, upper, cutoffs)
    replay, lps = independent_decision(q, read, lower, upper, cross, isolated)
    assert replay == expected, (q, read, report, radius, cutoffs, replay, expected)
    return replay, lps


def panel():
    half = F(1, 2)
    source = (half, half)
    ranges = ((F(2, 5), half), (half, F(3, 5)))
    radii = ((F(0), F(0)), (F(1, 100), F(1, 100)),
             (F(1, 100), F(1, 50)), (F(1, 50), F(1, 100)))
    q_main = F(3, 5)
    for early, late in radii:
        yield ("exact", q_main, source, source, early, late)
    for q, cross, isolated in product((F(4, 7), q_main, F(659, 1000)), ranges, ranges):
        yield ("interval", q, cross, isolated, F(1, 100), F(1, 50))
        yield ("interval", q, cross, isolated, F(1, 50), F(1, 100))
    for tag, cross, isolated, early, late in (
        ("all-pass", (F(1, 5), F(1, 3)), source, F(0), F(1, 100)),
        ("never-pass-0", (F(9, 10), F(19, 20)), source, F(0), F(1, 100)),
        ("isolated-limit", source, (F(3, 4), F(5, 6)), F(0), F(1, 100)),
        ("isolated-active", source, (F(3, 4), F(9, 10)), F(0), F(1, 100)),
        ("a-boundary", (F(3, 4), F(5, 6)), source, F(0), F(1, 100)),
        ("radius-boundary", source, source, F(2, 15), F(3, 20)),
        ("radius-beyond", source, source, F(3, 20), F(4, 25)),
    ):
        yield tag, q_main, cross, isolated, early, late


def verify_case(q, cross, isolated, radius_a, radius_c, rng):
    cutoffs = thresholds(q, cross, isolated)
    a_cut, c_cut, c_possible = cutoffs
    results = comparison(q, radius_a, radius_c, cutoffs)
    stable, transcript, *_ = results
    queries = []
    for read, cut, radius in ((0, a_cut, radius_a), (2, c_cut, radius_c), (2, c_possible, radius_c)):
        if cut is None or not 0 <= cut <= q:
            continue
        # At the inclusive pressure equality and on both sides of it.
        center = cut + radius if read == 0 or cut == c_possible else cut - radius
        queries.extend((read, report, radius) for report in (center - F(1, 10_000), center, center + F(1, 10_000))
                       if -radius <= report <= q + radius)
    for _ in range(6):
        u, v = sorted(F(rng.randrange(1001), 1000) * q for _ in range(2))
        a, c = u, v - u
        dec_a = stable_decision(q, 0, a, radius_a, cutoffs)
        dec_c = stable_decision(q, 2, c, radius_c, cutoffs)
        if stable and dec_a != AMBIGUOUS:
            assert dec_c == dec_a
        for read, actual, radius in ((0, a, radius_a), (2, c, radius_c)):
            offset = radius * F(rng.choice((-2, -1, 0, 1, 2)), 2)
            queries.append((read, actual + offset, radius))
    lps = 0
    for read, report, radius in set(queries):
        _, count = check_transcript(q, read, report, radius, cutoffs, cross, isolated)
        lps += count
    if not stable:
        a = a_cut + 2 * radius_a
        c = q - a
        for read, observation, radius, verdict in ((0, a - radius_a, radius_a, ACCEPT),
                                                   (2, c + radius_c, radius_c, AMBIGUOUS)):
            verified, count = check_transcript(q, read, observation, radius, cutoffs, cross, isolated)
            assert verified == verdict
            lps += count
    if not transcript:
        for read, observation, radius, verdict in ((0, a_cut + radius_a, radius_a, ACCEPT),
                                                   (2, c_cut + radius_c, radius_c, AMBIGUOUS)):
            verified, count = check_transcript(q, read, observation, radius, cutoffs, cross, isolated)
            assert verified == verdict
            lps += count
    return (*results, lps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare the regenerated CSV to its archive")
    args = parser.parse_args()
    start = process_time()
    buffer = StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("scenario", "local_share", "cross_lower", "cross_upper", "isolated_lower",
                     "isolated_upper", "radius_0", "radius_2", "all_report_dominance",
                     "per_report_dominance", "fallback_0", "fallback_2", "all_report_violation_mass",
                     "possible_transcript_violation_mass", "independent_lps"))
    cases = total = 0
    rng = Random(20261201)
    for tag, q, cross, isolated, a, c in panel():
        assert process_time() - start < 60, "CPU budget exhausted"
        result = verify_case(q, cross, isolated, a, c, rng)
        writer.writerow((tag, q, *cross, *isolated, a, c, *result))
        cases += 1
        total += result[-1]
        if tag == "exact":
            print(f"sensor radii {a}, {c}, worst-report fallback "
                  f"{100 * float(result[2]):.5f}%, {100 * float(result[3]):.5f}%, "
                  f"statewise violations {100 * float(result[4]):.6f}%")
    path = HERE / "regional-read-calibration.csv"
    if args.verify:
        assert path.read_bytes() == buffer.getvalue().encode()
    else:
        path.write_bytes(buffer.getvalue().encode())
    elapsed = process_time() - start
    assert elapsed < 60
    print(f"{cases} settings and {total} independent pressure LPs in {elapsed:.3f} CPU seconds.")


if __name__ == "__main__":
    main()
