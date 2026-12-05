"""Certify pressure-limited calibration with relative measurement error."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import product
import json
from pathlib import Path

import numpy as np

from pooled_throttle import (
    POOLS,
    REFERENCE_ERROR,
    ROOT,
    exact_separation,
    fixed_flow,
    fixed_head,
    matched_count,
    matching,
    pressure,
    pressure_from_mass,
    subsets,
    throttle_masses,
    write,
)


MAX_STRENGTH = Fraction(7, 8)
CAPS = tuple(map(Fraction, ("1.04", "1.08", "1.12", "1.20", "1.30")))
OPTIONS = ((), (0,), (0, 1), (1, 2), (0, 2), (0, 1, 2), (0, 1, 2, 3))


def bracket(predicate):
    """Bracket the transition of a false-to-true predicate with exact fractions."""
    low, high = Fraction(0), MAX_STRENGTH
    assert not predicate(low) and predicate(high)
    for _ in range(42):
        mid = (low + high) / 2
        if predicate(mid):
            high = mid
        else:
            low = mid
    return low, high


@cache
def safe_strength(n, count, r_max, cap, optimistic=False):
    if pressure(n, count, r_max, MAX_STRENGTH) <= cap:
        return MAX_STRENGTH
    bounds = bracket(lambda d: pressure(n, count, r_max, d) > cap)
    return bounds[int(optimistic)]


def low_pair_gap(n, count, weakening):
    return exact_separation(pressure(n, count, 0, weakening), pressure(n, count, 1, weakening))


def direct_threshold(n):
    if low_pair_gap(n, 2, MAX_STRENGTH) <= REFERENCE_ERROR:
        return ("", "", "", "")
    low, high = bracket(lambda d: low_pair_gap(n, 2, d) > REFERENCE_ERROR)
    return low, high, pressure(n, 2, 1, low), pressure(n, 2, 1, high)


def separation_upper(n, cap):
    if cap <= pressure(n, 2, 1, MAX_STRENGTH):
        upper_strength = safe_strength(n, 2, 1, cap, optimistic=True)
        return low_pair_gap(n, 2, upper_strength)
    mass_limit = 6*n*(cap-1)/(4*cap-1)
    unmatched, matched = throttle_masses(MAX_STRENGTH)
    return exact_separation(pressure_from_mass(n, mass_limit - 2*(matched-unmatched)), cap)


def verify_assemblies():
    checks = 0
    for n in (4, 8):
        for bits in product((0, 1), repeat=n//4):
            mates = matching(bits)
            for mask in subsets(n):
                r = matched_count(mates, mask)
                for weakening in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), MAX_STRENGTH):
                    predicted = pressure(n, len(mask), r, weakening)
                    for solve in (fixed_head, fixed_flow):
                        observed = solve(n, mates, mask, float(weakening))
                        np.testing.assert_allclose(observed, float(predicted), rtol=1e-12, atol=1e-12)
                        checks += 1
    return checks


def bits_of(mask):
    while mask:
        least = mask & -mask
        yield least.bit_length()-1
        mask -= least


@dataclass(frozen=True)
class Probe:
    selected: tuple
    worlds_by_count: tuple


def catalog(worlds):
    mates = list(map(matching, worlds))
    choices = {}
    for local in product(OPTIONS, repeat=4):
        selected = tuple(4*i+p for i, ports in enumerate(local) for p in ports)
        counts = [matched_count(m, selected) for m in mates]
        if max(counts) == min(counts):
            continue
        groups = tuple(sum(1 << j for j, c in enumerate(counts) if c == r) for r in range(max(counts)+1))
        choices.setdefault((len(selected), groups), Probe(selected, groups))
    return tuple(choices.values())


@cache
def intervals(count, r_max, cap, optimistic):
    weakening = safe_strength(16, count, r_max, cap, optimistic)
    ps = [pressure(16, count, r, weakening) for r in range(r_max+1)]
    lower = [p*(1-REFERENCE_ERROR) for p in ps]
    upper = [p*(1+REFERENCE_ERROR) for p in ps]
    compatibility = tuple(tuple(i for i in range(j+1) if upper[i] >= lower[j]) for j in range(len(ps)))
    return weakening, compatibility


def transitions(state, probe, cap, optimistic):
    groups = [group & state for group in probe.worlds_by_count]
    while not groups[-1]:
        groups.pop()
    weakening, overlaps = intervals(len(probe.selected), len(groups)-1, cap, optimistic)
    successors = {sum(groups[i] for i in overlaps[j]) for j, group in enumerate(groups) if group}
    return weakening, tuple(sorted(successors))


class PolicySearch:
    def __init__(self, actions, cap, optimistic, transition=transitions):
        self.actions = actions
        self.cap = cap
        self.optimistic = optimistic
        self.transition = transition
        self.possible = cache(self.possible)
        self.best_probe = cache(self.best_probe)
        self.cheapest_policy = cache(self.cheapest_policy)

    def possible(self, state):
        distinct = {}
        for action in self.actions:
            weakening, successors = self.transition(state, action, self.cap, self.optimistic)
            if state in successors:
                continue
            minimum = (len(action.selected), action.selected)
            old = distinct.get(successors)
            if old is None or minimum < (len(old[0].selected), old[0].selected):
                distinct[successors] = action, weakening
        return sorted(((successors, action, weakening) for successors, (action, weakening) in distinct.items()),
                      key=lambda x: (max(s.bit_count() for s in x[0]), len(x[1].selected), x[1].selected))

    def best_probe(self, state, depth):
        if state.bit_count() == 1:
            return ()
        if depth == 0 or state.bit_count() > 5**depth:
            return None
        for successors, action, weakening in self.possible(state):
            if max(s.bit_count() for s in successors) > 5**(depth-1):
                break
            if all(self.best_probe(s, depth-1) is not None for s in successors):
                return action, weakening, successors
        return None


    def cheapest_policy(self, state, depth):
        if state.bit_count() == 1:
            return 0, ()
        if self.best_probe(state, depth) is None:
            return None
        best = None
        for successors, action, weakening in self.possible(state):
            if max(s.bit_count() for s in successors) > 5**(depth-1):
                break
            if not all(self.best_probe(s, depth-1) is not None for s in successors):
                continue
            cost = len(action.selected) + max(self.cheapest_policy(s, depth-1)[0] for s in successors)
            if best is None or cost < best[0]:
                best = cost, (action, weakening, successors)
        return best


def verify_policy(search, worlds, state, depth):
    entries = {}
    checked = 0

    @cache
    def visit(mask, left):
        nonlocal checked
        if mask.bit_count() == 1:
            return 0, 0
        cost, (action, d, successors) = search.cheapest_policy(mask, left)
        exact = {}
        for i in bits_of(mask):
            mates = matching(worlds[i])
            p = pressure(16, len(action.selected), matched_count(mates, action.selected), d)
            assert p <= search.cap
            np.testing.assert_allclose(fixed_flow(16, mates, action.selected, float(d)), float(p),
                                       rtol=1e-12, atol=1e-12)
            checked += 1
            exact[i] = p * (1-REFERENCE_ERROR), p * (1+REFERENCE_ERROR)
        independent = {sum(1 << i for i, (a, b) in exact.items() if a <= lo <= b) for lo, _ in exact.values()}
        assert independent == set(successors)
        paths = [visit(s, left-1) for s in successors]
        entries[f"{mask:04x}/{left}"] = {
            "selected": action.selected, "weakening": str(d), "successors": [f"{s:04x}" for s in successors],
        }
        assert cost == len(action.selected) + max(p[1] for p in paths)
        return 1 + max(p[0] for p in paths), cost

    calls, valve_throttles = visit(state, depth)
    assert calls == depth
    return entries, valve_throttles, checked


def adaptive(out):
    worlds = list(product((0, 1), repeat=4))
    actions = catalog(worlds)
    assert len(POOLS) == 3 and all(sum(row) == 3 for row in POOLS)
    state = (1 << len(worlds)) - 1
    policies, rows = [], []
    for cap in CAPS:
        direct = safe_strength(16, 2, 1, cap)
        pooled = safe_strength(16, 6, 3, cap)
        if separation_upper(16, cap) <= REFERENCE_ERROR:
            rows.append((cap, len(actions), "unidentifiable", "", "", direct, pooled))
            continue
        feasible = PolicySearch(actions, cap, optimistic=False)
        optimistic = PolicySearch(actions, cap, optimistic=True)
        limit = min((d for d in range(1, 5) if feasible.best_probe(state, d) is not None), default=5)
        lower_bound = min((d for d in range(1, limit+1) if optimistic.best_probe(state, d) is not None), default=5)
        assert limit == lower_bound
        if limit == 5:
            rows.append((cap, len(actions), "more-than-four", "", "", direct, pooled))
        else:
            policy, valve_throttles, checks = verify_policy(feasible, worlds, state, limit)
            assert valve_throttles == optimistic.cheapest_policy(state, limit)[0]
            rows.append((cap, len(actions), limit, valve_throttles, checks, direct, pooled))
            policies.append({"cap": str(cap), "depth": limit, "steps": policy})
    def permits_three(cap):
        conservative = PolicySearch(actions, cap, optimistic=False).best_probe(state, 3)
        optimistic = PolicySearch(actions, cap, optimistic=True).best_probe(state, 3)
        assert (conservative is None) == (optimistic is None)
        return conservative is not None

    lower, upper = Fraction("1.20"), Fraction("1.30")
    assert not permits_three(lower) and permits_three(upper)
    for _ in range(10):
        mid = (lower+upper)/2
        if permits_three(mid):
            upper = mid
        else:
            lower = mid
    pooled_lower, pooled_upper = bracket(lambda d: low_pair_gap(16, 6, d) > REFERENCE_ERROR)
    write(out / "safe-throttle-three-read.csv", "design cap_lower cap_upper exact_cap_lower exact_cap_upper", [
        ("adaptive", lower, upper, str(lower), str(upper)),
        ("fixed-pooled", pressure(16, 6, 3, pooled_lower), pressure(16, 6, 3, pooled_upper),
         str(pressure(16, 6, 3, pooled_lower)), str(pressure(16, 6, 3, pooled_upper))),
    ])
    refined = PolicySearch(actions, upper, optimistic=False)
    policy, valves, checks = verify_policy(refined, worlds, state, 3)
    policies.append({"cap": str(upper), "depth": 3, "worst_valve_throttles": valves,
                     "independent_checks": checks, "steps": policy})

    write(out / "safe-throttle-adaptive.csv", "calibration_cap candidate_subsets worst_pressure_reads "
          "worst_valve_throttles independent_path_checks direct_strength pooled_strength", rows)
    (out / "safe-throttle-policies.json").write_text(json.dumps(policies, indent=2) + "\n")


def run(out):
    checked = verify_assemblies()
    print(f"Independent steady solves: {checked}", flush=True)
    direct, detail = [], []
    for n in (8, 16, 32, 64):
        threshold = direct_threshold(n)
        direct.append((n, *threshold, *map(str, threshold[2:])))
        for cap in CAPS:
            upper = separation_upper(n, cap)
            d = safe_strength(n, 2, 1, cap)
            exact_gap = low_pair_gap(n, 2, d)
            pooled_gap = low_pair_gap(n, 6, safe_strength(n, 6, 3, cap)) if n == 16 else ""
            assert exact_gap <= upper
            detail.append((n, cap, upper, int(upper <= REFERENCE_ERROR), d, exact_gap,
                           int(exact_gap > REFERENCE_ERROR), pooled_gap,
                           int(pooled_gap > REFERENCE_ERROR) if n == 16 else ""))
    write(out / "safe-throttle-threshold.csv", "ports strength_infeasible strength_feasible cap_infeasible cap_feasible "
          "exact_cap_infeasible exact_cap_feasible",
          direct)
    write(out / "safe-throttle-grid.csv", "ports calibration_cap neighbor_gap_upper nonidentifiable_bound "
          "direct_strength direct_gap direct_guarantee pooled_gap pooled_guarantee", detail)
    adaptive(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    run(parser.parse_args().output)
