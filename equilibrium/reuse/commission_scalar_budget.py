"""Certify report budgets of local acquisition schedules on the hidden-module family."""

import argparse
from fractions import Fraction as F
from itertools import product
from math import comb, log
from pathlib import Path

import numpy as np
from scipy.stats import binom

from pair_exact import check_local_thresholds
from saigup_inlet import ROOT
from saigup_layout_transfer import write_rows


DELTA = F(1, 20)
BIAS = F(1, 2)
REPORT_TOLERANCE = F(1, 400)


def exact_rank_error(n, arms, keep):
    """Upper failure probability, treating all ties as losses, in exact integers."""
    base = 1 << n
    bad_tail = base
    survival = 0
    for good in range(n + 1):
        below = base - bad_tail
        if below:
            term = below ** (arms - 1)
            cdf = term
            for j in range(1, keep):
                term = term * (arms - j) * bad_tail // (j * below)
                cdf += term
            survival += comb(n, good) * 3**good * cdf
        bad_tail -= comb(n, good)
    return 1 - F(survival, 1 << (n * (arms + 1)))


def choose_trials(arms, keep, delta):
    # A floating estimate locates the threshold. Only the exact check
    # determines acceptance, so a rounding error cannot weaken coverage.
    for n in range(1, 2048):
        counts = np.arange(n + 1)
        q = binom.sf(counts - 1, n, 0.5)
        approx = binom.pmf(counts, n, 0.75) @ binom.sf(keep - 1, arms - 1, q)
        if approx <= float(delta) + 1e-10:
            exact = exact_rank_error(n, arms, keep)
            if exact <= delta:
                return n, exact
    raise RuntimeError("No qualifying round within the numerical audit range")


def check_rank_arithmetic():
    # Independent enumeration of the count vectors in a tiny complete phase.
    n, arms = 3, 4
    for keep in (1, 2, 3):
        mass = 0
        for good, *bad in product(range(n + 1), repeat=arms):
            if sum(r >= good for r in bad) >= keep:
                weight = comb(n, good) * 3**good
                for r in bad:
                    weight *= comb(n, r)
                mass += weight
        assert F(mass, 1 << (n * (arms + 1))) == exact_rank_error(n, arms, keep)


def verify_groups(size):
    check_local_thresholds(size)
    possible = [F(j, 3 * size) for j in (4, 6, 8)]
    assert all(
        a * (1 + REPORT_TOLERANCE) < b * (1 - REPORT_TOLERANCE) for a, b in zip(possible, possible[1:])
    )
    for bits in product((0, 1), repeat=4):
        flows = [F(2 + 2 * v, 3 * size) for v in bits]
        sums = [sum(flows[a : a + 2]) for a in (0, 2)]
        for signs in product((-1, 1), repeat=2):
            reported = [q * (1 + REPORT_TOLERANCE * s) for q, s in zip(sums, signs, strict=True)]
            decoded = [
                next(
                    i
                    for i, c in enumerate(possible)
                    if c * (1 - REPORT_TOLERANCE) <= z <= c * (1 + REPORT_TOLERANCE)
                )
                for z in reported
            ]
            assert sum(decoded) % 2 == sum(bits) % 2


def audit(modules):
    meters = 8
    ports = 8 * max(4, (meters + 1) // 2) * modules
    verify_groups(ports)
    n, uniform_error = choose_trials(modules, 1, DELTA)
    uniform = 2 * modules * n
    rounds = []
    adaptive_error = F(0)
    m, step = modules, 1
    while m > 1:
        keep = m // 2
        budget = DELTA / (2**step)
        k, failure = choose_trials(m, keep, budget)
        adaptive_error += failure
        rounds.append((modules, step, m, keep, k, float(budget), float(failure), 2 * m * k))
        m, step = keep, step + 1
    adaptive = sum(r[-1] for r in rounds)
    adaptive_states = sum(r[4] for r in rounds)
    assert adaptive_states > n
    crossover = str(F(uniform - adaptive, adaptive_states - n)) if uniform > adaptive else ""
    assert adaptive_error < DELTA
    divergence = -0.5 * log(1 - float(BIAS) ** 2)
    confidence = -0.5 * log(4 * float(DELTA) * float(1 - DELTA))
    lower = (modules - 1) * confidence / (2 * divergence)
    return (
        modules,
        meters,
        ports,
        n,
        uniform,
        float(uniform_error),
        adaptive,
        float(adaptive_error),
        int(np.ceil(lower)),
        adaptive_states,
        crossover,
    ), rounds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT)
    args = p.parse_args()
    check_rank_arithmetic()
    results, details = [], []
    for k in (4, 16, 64, 256):
        row, rounds = audit(k)
        results.append(row)
        details.extend(rounds)
    write_rows(
        args.output / "commission-scalar-budget.csv",
        "modules meters ports uniform_states_per_module uniform_reports uniform_error_upper adaptive_reports adaptive_error_upper adaptive_hard_cap_lower_bound adaptive_synchronized_states state_price_at_cost_tie",
        results,
    )
    write_rows(
        args.output / "commission-scalar-rounds.csv",
        "modules round active keep states_per_module error_allocation error_upper scalar_reports",
        details,
    )
