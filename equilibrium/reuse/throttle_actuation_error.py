"""Exact pressure read intervals for commands with bounded valve-setting error."""

import argparse
from fractions import Fraction
from functools import cache
from itertools import combinations, pairwise, product
import json
from math import comb
from pathlib import Path

import numpy as np

from pooled_throttle import (
    REFERENCE_ERROR, ROOT, fixed_flow, fixed_head, matched_count, matching, pressure, write,
)
from safe_throttle import MAX_STRENGTH, PolicySearch, bits_of, catalog, safe_strength


N = 16
CAPS = tuple(map(Fraction, ("1.08", "1.12", "1.20", "1.30")))
ERRORS = tuple(map(Fraction, ("0", ".0025", ".005", ".01", ".02", ".03")))
NOISELESS_LIMIT = MAX_STRENGTH / (30 + MAX_STRENGTH)


def weak_ratio(error):
    return (1-error) / (1+error)


def reported_interval(k, r, high, error):
    low = high * weak_ratio(error)
    return (1-REFERENCE_ERROR)*pressure(N, k, r, low), (1+REFERENCE_ERROR)*pressure(N, k, r, high)


def read_gap(k, r_high, strength, error):
    high_low, _ = reported_interval(k, r_high, strength, error)
    _, low_high = reported_interval(k, r_high-1, strength, error)
    return high_low - low_high


def rational_pressure(k, r):
    """Return the ascending quadratic numerator and denominator in weakening."""
    four_fifteenths, third = Fraction(4, 15), Fraction(1, 3)
    common_linear = -four_fifteenths - third
    common_quadratic = four_fifteenths * third
    weighted = (k - 2*r) * third + 2*r * four_fifteenths
    return tuple(
        (Fraction(1), common_linear - scale*k, common_quadratic + scale*weighted)
        for scale in (Fraction(1, 6*N), Fraction(2, 3*N))
    )


def multiply(a, b):
    return tuple(sum(a[i]*b[j-i] for i in range(max(0, j-len(b)+1), min(j+1, len(a))))
                 for j in range(len(a)+len(b)-1))


@cache
def separating_quartic(k, r_high, error, r_low=None):
    gain = weak_ratio(error)
    high_n, high_d = rational_pressure(k, r_high)
    low_n, low_d = rational_pressure(k, r_high-1 if r_low is None else r_low)
    positive = multiply(tuple(v*gain**i for i, v in enumerate(high_n)), low_d)
    negative = multiply(low_n, tuple(v*gain**i for i, v in enumerate(high_d)))
    return tuple((1-REFERENCE_ERROR)*a-(1+REFERENCE_ERROR)*b for a, b in zip(positive, negative, strict=True))


def bernstein(poly, high):
    degree = len(poly)-1
    scaled = [coef*high**i for i, coef in enumerate(poly)]
    return tuple(sum(scaled[j]*Fraction(comb(i, j), comb(degree, j)) for j in range(i+1))
                 for i in range(degree+1))


def subdivide(coefficients):
    left, right = [], []
    while coefficients:
        left.append(coefficients[0])
        right.append(coefficients[-1])
        coefficients = tuple((a+b)/2 for a, b in zip(coefficients, coefficients[1:]))
    return tuple(left), tuple(reversed(right))


def seek_positive(values, lower, upper, depth=32):
    """Certify absence, find a rational positive witness, or return unresolved."""
    if max(values) <= 0:
        return "no", None
    if values[-1] > 0:
        return "yes", upper
    if values[0] > 0:
        return "yes", lower
    if depth == 0:
        return "open", None
    left, right = subdivide(values)
    mid = (lower+upper)/2
    upper_result = seek_positive(right, mid, upper, depth-1)
    if upper_result[0] == "yes":
        return upper_result
    lower_result = seek_positive(left, lower, mid, depth-1)
    if lower_result[0] == "yes":
        return lower_result
    return ("open" if "open" in (upper_result[0], lower_result[0]) else "no"), None


def shape_test(k, r, cap, error):
    # Feasible endpoint yields a realizable test; the slightly larger optimistic
    # endpoint bounds every safe strength from above.
    high = safe_strength(N, k, r, cap)
    outer = safe_strength(N, k, r, cap, optimistic=True)
    if read_gap(k, r, high, error) > 0:
        return "yes", high
    poly = separating_quartic(k, r, error)
    if seek_positive(bernstein(poly, outer), 0, outer)[0] == "no":
        return "no", None
    inner_result = seek_positive(bernstein(poly, high), 0, high)
    if inner_result[0] == "yes":
        assert read_gap(k, r, inner_result[1], error) > 0
        return inner_result
    return "open", None


def shapes(known):
    local = [(0, 0), (1, 0), (2, 0), (3, 1), (4, 2)]
    if not known:
        local.append((2, 1))
    paths = {(2, 1): ()}
    for _ in range(N//4-1):
        paths = {(k+ports, r+mates): trail+((ports, mates),)
                 for (k, r), trail in paths.items() for ports, mates in local}
    return dict(sorted(paths.items()))


PADDING = shapes(known=True)
NEIGHBOR = shapes(known=False)


def search_shapes(possible, cap, error):
    if error >= NOISELESS_LIMIT:
        return "no", None
    unresolved = False
    for k, r in possible:
        result, high = shape_test(k, r, cap, error)
        if result == "yes":
            return "yes", (k, r, high)
        unresolved |= result == "open"
    return ("open" if unresolved else "no"), None


def fixed_schedule(stages, cap, error):
    smallest = None
    for k, r_max in stages:
        high = safe_strength(N, k, r_max, cap)
        score = min(read_gap(k, r, high, error) for r in range(1, r_max+1))
        smallest = score if smallest is None else min(smallest, score)
    return smallest


def tolerance(check):
    low, high = ERRORS[0], ERRORS[-1]
    if check(low) != "yes":
        return "", ""
    assert check(high) == "no"
    for _ in range(17):
        mid = (low+high)/2
        decision = check(mid)
        if decision == "open":
            break
        if decision == "yes":
            low = mid
        else:
            high = mid
    return low, high


def service_gap(error):
    """Distance from the ideal cap with service valves independently perturbed."""
    half = Fraction(1, 2)
    cap = (pressure(N, 2, 0) + pressure(N, 2, 1)) / 2
    lower_fail = pressure(N, 2, 1, half*(1-error))
    upper_pass = pressure(N, 2, 0, half*(1+error))
    return min(lower_fail-cap, cap-upper_pass)


def certify_dominance(error):
    for k in range(2, N+1):
        for lo, hi in combinations(range(k//2+1), 2):
            poly = separating_quartic(k, hi, error, lo)
            signs = tuple(coef > 0 for coef in bernstein(poly, MAX_STRENGTH) if coef)
            assert not signs[0]
            if sum(a != b for a, b in pairwise(signs)) > 1:
                return False
    return True


@cache
def uncertain_intervals(count, r_max, cap, optimistic, error):
    high = safe_strength(N, count, r_max, cap, optimistic)
    limits = [reported_interval(count, r, high, error) for r in range(r_max+1)]
    compatible = tuple(tuple(i for i in range(j+1) if limits[i][1] >= low)
                       for j, (low, _) in enumerate(limits))
    return high, compatible


def uncertain_transitions(state, probe, cap, optimistic, error):
    groups = [group & state for group in probe.worlds_by_count]
    while not groups[-1]:
        groups.pop()
    strength, overlaps = uncertain_intervals(len(probe.selected), len(groups)-1, cap, optimistic, error)
    successors = {sum(groups[i] for i in overlaps[j]) for j, group in enumerate(groups) if group}
    return strength, tuple(sorted(successors))


def verify_policy(search, state, depth, worlds, error):
    entries = {}
    checks = 0

    @cache
    def visit(mask, remaining):
        nonlocal checks
        if mask.bit_count() == 1:
            return 0, 0
        action, high, successors = search.best_probe(mask, remaining)
        exact = {}
        for i in bits_of(mask):
            world = matching(worlds[i])
            k, r = len(action.selected), matched_count(world, action.selected)
            for actual in (high, high*weak_ratio(error)):
                p = pressure(N, k, r, actual)
                assert p <= search.cap
                np.testing.assert_allclose(fixed_flow(N, world, action.selected, float(actual)), float(p),
                                           rtol=1e-12, atol=1e-12)
                checks += 1
            exact[i] = reported_interval(k, r, high, error)
        independent = {sum(1 << i for i, (a, b) in exact.items() if a <= lo <= b) for lo, _ in exact.values()}
        assert independent == set(successors)
        paths = [visit(s, remaining-1) for s in successors]
        entries[f"{mask:04x}/{remaining}"] = {
            "selected": action.selected,
            "command": str(high/(1+error)),
            "high_weakening": str(high),
            "successors": [f"{s:04x}" for s in successors],
        }
        return 1+max(p[0] for p in paths), len(action.selected)+max(p[1] for p in paths)

    calls, selections = visit(state, depth)
    assert calls == depth
    return entries, selections, checks


def adaptive(output):
    cap = Fraction("1.30")
    worlds = list(product((0, 1), repeat=N//4))
    state = (1 << len(worlds))-1
    actions = catalog(worlds)

    def run_search(error, depth):
        if not certify_dominance(error):
            return "open", None, None

        def transition(state, probe, cap, optimistic):
            return uncertain_transitions(state, probe, cap, optimistic, error)

        feasible = PolicySearch(actions, cap, False, transition)
        lower = PolicySearch(actions, cap, True, transition)
        a = next((d for d in range(1, depth+1) if feasible.best_probe(state, d) is not None), None)
        b = next((d for d in range(1, depth+1) if lower.best_probe(state, d) is not None), None)
        if a != b:
            return "open", None, None
        return ("yes" if a is not None else "no"), a, feasible

    rows, policies = [], []
    for e in ERRORS[:3]:
        status, depth, search = run_search(e, 4)
        if status == "yes":
            entries, selections, checks = verify_policy(search, state, depth, worlds, e)
            rows.append((e, depth, selections, checks))
            policies.append({"error": str(e), "depth": depth, "steps": entries})
        else:
            rows.append((e, status, "", ""))
    a, b = Fraction(0), Fraction(".01")
    assert run_search(a, 3)[0] == "yes" and run_search(b, 3)[0] == "no"
    for _ in range(12):
        mid = (a+b)/2
        status, _, _ = run_search(mid, 3)
        if status == "open":
            break
        if status == "yes":
            a = mid
        else:
            b = mid
    status, depth, search = run_search(a, 3)
    assert status == "yes"
    entries, selections, checks = verify_policy(search, state, depth, worlds, a)
    policies.append({"error": str(a), "depth": depth, "steps": entries})
    (output / "throttle-actuation-policies.json").write_text(json.dumps(policies, indent=2) + "\n")
    write(output / "throttle-actuation-adaptive.csv", "actuation_relative_error worst_pressure_reads "
          "witness_valve_settings independently_checked_endpoints", rows)
    write(output / "throttle-actuation-three-optimum.csv", "calibration_cap feasible_error_lower "
          "infeasible_error_upper exact_lower exact_upper witness_valve_settings independently_checked_endpoints",
          [(cap, a, b, str(a), str(b), selections, checks)])


def verify_assemblies():
    checks = 0
    masks = ((0,1), (0,1,5,6), (0,1,4,5,8,9), tuple(i for i in range(N) if i not in (2,3)))
    for bits in product((0, 1), repeat=N//4):
        mates = matching(bits)
        for selected in masks:
            k, r = len(selected), matched_count(mates, selected)
            for error in (Fraction(".005"), Fraction(".01")):
                high = safe_strength(N, k, r, Fraction("1.30"))
                low = high*weak_ratio(error)
                lower_true, upper_true = pressure(N, k, r, low), pressure(N, k, r, high)
                mixed = np.array([float((low, high)[i % 2]) for i in range(k)])
                for solve in (fixed_head, fixed_flow):
                    observed = [solve(N, mates, selected, d) for d in (float(low), mixed, float(high))]
                    np.testing.assert_allclose(np.array(observed)[[0,2]], [float(lower_true),float(upper_true)],
                                               rtol=1e-12, atol=1e-12)
                    assert observed[0] < observed[1] < observed[2]
                    checks += 3
                for r_test in range(1, k//2+1):
                    poly = separating_quartic(k, r_test, error)
                    assert (sum(coef*high**i for i, coef in enumerate(poly)) > 0) == (
                        read_gap(k, r_test, high, error) > 0)
    return checks


def run(output):
    print(f"Independent endpoint and mixed-setting solves: {verify_assemblies()}", flush=True)
    pair, three = ((2, 1),), ((6, 3), (4, 2), (2, 1))
    rows, bounds, witnesses = [], [], []
    for cap in CAPS:
        for error in ERRORS:
            direct = fixed_schedule(pair, cap, error)
            pooled = fixed_schedule(three, cap, error)
            padded, found = search_shapes(PADDING, cap, error)
            neighbor, _ = search_shapes(NEIGHBOR, cap, error)
            rows.append((cap, error, direct, pooled, padded, neighbor, service_gap(error)))
            if found:
                k, r, high = found
                r0_hi = reported_interval(k, r-1, high, error)[1]
                r1_lo = reported_interval(k, r, high, error)[0]
                assert r1_lo > r0_hi and pressure(N, k, r, high) <= cap
                pads = "|".join(f"{p}:{c}" for p, c in PADDING[k, r])
                witnesses.append((cap, error, k, pads, str(high), high/(1+error), r0_hi, r1_lo))
        tests = {
            "direct-four": lambda a: "yes" if fixed_schedule(pair, cap, a) > 0 else "no",
            "simple-three": lambda a: "yes" if fixed_schedule(three, cap, a) > 0 else "no",
            "padded-four": lambda a: search_shapes(PADDING, cap, a)[0],
            "neighbor-upper": lambda a: search_shapes(NEIGHBOR, cap, a)[0],
        }
        for method, check in tests.items():
            bounds.append((cap, method, *tolerance(check)))
    write(output / "throttle-actuation-grid.csv", "cap actuation_relative_error direct_report_gap "
          "three_report_gap padded_probe one_bit_neighbor_separation service_true_label_margin", rows)
    write(output / "throttle-actuation-tolerance.csv", "cap design feasible_error_lower infeasible_error_upper", bounds)
    write(output / "throttle-actuation-witnesses.csv", "cap actuation_relative_error valves_per_test "
          "padding_valves_to_matching_count exact_high_weakening command lower_count_report_upper higher_count_report_lower",
          witnesses)
    write(output / "throttle-actuation-service.csv", "measured_pressure_error noiseless_universal_actuation_limit "
          "service_label_tolerance_lower service_label_tolerance_upper",
          [(REFERENCE_ERROR, NOISELESS_LIMIT, *tolerance(lambda a: "yes" if service_gap(a) > 0 else "no"))])
    adaptive(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    run(parser.parse_args().output)
