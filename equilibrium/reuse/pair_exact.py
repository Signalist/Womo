"""Verify the meter-budget lower bound for exact compatible parallel pressures."""

import argparse
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

from pair_budget import ERROR_FACTOR, FLOW_PERTURBATION, UNIT, WIDTHS, best, populations, value
from saigup_inlet import ROOT, fixed_flux, fixed_head
from saigup_layout_transfer import DOUBLE, FREE, write_rows


MAX_ENERGY = F(143, 20)


def loss(q):
    return q * q / (1 + q)


def header(q, j):
    return 1 / (1 - loss(q[j]) - loss(q[j + 1]))


def check_local_thresholds(size):
    """Verify the trial/same-meter exact-pressure sandwich on whole flow boxes."""
    t, e = ERROR_FACTOR, FLOW_PERTURBATION
    cap = 1 + (t / size) ** 2 * MAX_ENERGY
    required_loss = 1 - 1 / cap
    largest = F(4, 3) + e
    assert (2 * largest) ** 2 < MAX_ENERGY
    assert loss(F(1, 2)) > required_loss
    decide = {}
    for left, right in product(WIDTHS, repeat=2):
        for a, b in product(range(left + 1), range(right + 1)):
            x, y = F(2 * (left + a), 3), F(2 * (right + b), 3)
            certifies = x * x + y * y < MAX_ENERGY
            if certifies:
                assert (x + left * e) ** 2 + (y + right * e) ** 2 < MAX_ENERGY
            else:
                lo = loss((x - left * e) / size) + loss((y - right * e) / size)
                assert lo > required_loss
            decide[left, right, a, b] = certifies
    return cap, decide


def pressure_by_assembly(q, target):
    size = len(q)
    src = size
    a = np.r_[np.full(size, src), np.arange(size)]
    b = np.r_[np.arange(size), np.full(size, src + 1)]
    g = np.r_[np.ones(size), [float(x / (1 - x)) for x in q]]
    np.testing.assert_allclose(fixed_head(a, b, g, src), 1, rtol=0, atol=3e-12)
    g[target : target + 2] *= 0.5
    fx = fixed_flux(a, b, g, src)[0][src]
    hd = fixed_head(a, b, g, src)
    np.testing.assert_allclose([fx, hd], float(header(q, target)), rtol=0, atol=3e-12)


def adversarial_flow(q, groups, j):
    """Realize a high-pressure completion with exactly the original true meter sums."""
    target = {j, j + 1}
    covered = {i for g in groups for i in g}
    completion = list(q)
    for g in groups:
        affected = target.intersection(g)
        if len(affected) == 1:
            measured = sum(q[i] for i in g)
            for i in g:
                completion[i] = measured if i in affected else F(0)
    uncovered_hit = target.difference(covered)
    if uncovered_hit:
        available = set(range(len(q))).difference(covered)
        residual = sum(q[i] for i in available)
        chosen = min(uncovered_hit)
        for i in available:
            completion[i] = residual if i == chosen else F(0)
    positive = [x + (y - x) / 10**6 for x, y in zip(completion, q, strict=True)]
    assert sum(positive) == 1 and min(positive) > 0
    assert all(sum(positive[i] for i in g) == sum(q[i] for i in g) for g in groups)
    return positive


def check_witnesses(laws, budget, cap, decision):
    """Cross-check actual indistinguishable pressures in the two-meter configurations."""
    size = len(laws[0][0])
    attempts, witnesses = set(), []
    for left, right in product(WIDTHS, repeat=2):
        crossing = size // 2 - 1
        first = crossing + 1 - left
        groups = [tuple(range(first, crossing + 1)), tuple(range(crossing + 1, crossing + 1 + right))]
        end = groups[-1][-1] + 1
        groups.extend(tuple(range(end + 2 * i, end + 2 * i + 2)) for i in range(budget - 2))
        for law in laws:
            for state in law:
                counts = tuple(sum(state[i] == 4 for i in g) for g in groups[:2])
                kind = (left, right, *counts)
                for j in (crossing, first - 1, 0):
                    if j == crossing and decision[kind]:
                        continue
                    key = (kind, j)
                    if key in attempts:
                        continue
                    attempts.add(key)
                    q = [F(x, 3 * size) for x in state]
                    alternative = adversarial_flow(q, groups, j)
                    assert header(q, j) < cap < header(alternative, j)
                    pressure_by_assembly(q, j)
                    pressure_by_assembly(alternative, j)
                    witnesses.append(
                        (
                            "|".join("-".join(map(str, g)) for g in groups),
                            j,
                            "".join(str(x) for x in state),
                            "|".join(str(sum(q[i] for i in g)) for g in groups),
                            str(cap),
                            str(header(q, j)),
                            str(header(alternative, j)),
                        )
                    )
    return witnesses


def verify(budget, rows):
    laws = list(populations(budget, min_repeats=4))
    size = len(laws[0][0])
    cap, decide = check_local_thresholds(size)
    t, e = ERROR_FACTOR, FLOW_PERTURBATION
    assert t * 2 * budget * (F(4, 3) + e) / size < F(1, 2)
    tables = []
    for law in laws:
        reward = {}
        for i, left, right in product(range(size), (FREE, *WIDTHS), (FREE, *WIDTHS)):
            if i + max(1, right) > size or (i and i < max(1, left)):
                continue
            crossing = 0
            if i and left and right:
                crossing = sum(
                    decide[
                        left,
                        right,
                        sum(x == 4 for x in row[i - left : i]),
                        sum(x == 4 for x in row[i : i + right]),
                    ]
                    for row in law
                )
            reward[i, left, right] = UNIT * (right == DOUBLE) + int(F(UNIT * crossing, len(law)))
            assert F(UNIT * crossing, len(law)).denominator == 1
        tables.append(reward)
    a, b = tables
    pooled = {key: n + b[key] for key, n in a.items()}
    upper = 16 * budget + 8 * (budget - 1)
    gap = 3 * (budget - 1)
    assert best(size, budget, a) == best(size, budget, b) == upper
    assert best(size, budget, pooled) == 2 * (upper - gap)
    optimal = [
        tuple((i, i + 1) for i in range(start, start + 2 * budget, 2)) for start in (0, size // 2)
    ]
    assert value(optimal[0], a) + value(optimal[1], a) == 2 * (upper - gap)
    assert value(optimal[0], b) + value(optimal[1], b) == 2 * (upper - gap)
    witnesses = check_witnesses(laws, budget, cap, decide) if budget == 8 else []
    rows.extend(witnesses)
    regret = F(gap, UNIT)
    full_support_mix = regret / (2 * (regret + size - 1))
    assert (1 - full_support_mix) * regret - full_support_mix * (size - 1) == regret / 2
    count = sum(comb(j, p) * comb(size - p, j) for j in range(budget + 1) for p in range(j + 1))
    return budget, size, count, str(F(upper, UNIT)), str(regret), len(witnesses), str(full_support_mix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "pair-exact.csv")
    parser.add_argument("--witness-output", type=Path)
    args = parser.parse_args()
    witnesses = []
    write_rows(
        args.output,
        "budget ports feasible_layouts full_information_yield exact_minimax_regret matched_pressure_witnesses common_mix_for_half_bound",
        [verify(b, witnesses) for b in (2, 4, 8, 16, 32)],
    )
    if args.witness_output is not None:
        write_rows(
            args.witness_output,
            "groups target normalized_flow_numerators same_meter_sums cap pass_pressure reject_pressure",
            witnesses,
        )
