"""Check the sharp regret of pair-meter placement for arbitrary installation budgets."""

import argparse
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path

from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, FREE, SINGLE, optimize_path, write_rows


WIDTHS = (SINGLE, DOUBLE)
UNIT = 16
PASS_CAP = F(15, 2)
ERROR_FACTOR = F(401, 399)
FLOW_PERTURBATION = F(1, 1000)


def populations(budget, *, min_repeats=1):
    repeats = max(min_repeats, (budget + 1) // 2)
    choices = [
        [bits for bits in product((2, 4), repeat=4) if bits.count(4) % 2 == parity] for parity in (0, 1)
    ]
    for phase in (0, 1):
        yield [
            a * repeats
            + tuple(6 - v for v in a) * repeats
            + b * repeats
            + tuple(6 - v for v in b) * repeats
            for a, b in product(choices[phase], choices[1 - phase])
        ]


def enumerate_pressures_and_rewards(laws, budget):
    """Compute expected local rewards from every state in the two populations."""
    size = len(laws[0][0])
    cap = 1 + (ERROR_FACTOR / size) ** 2 * PASS_CAP
    largest_flow = F(4, 3) + FLOW_PERTURBATION
    assert 2 * largest_flow**2 < ERROR_FACTOR**2 * PASS_CAP
    assert ERROR_FACTOR * 2 * budget * largest_flow / size < F(1, 2)
    assert cap - 1 < F(1, 4)
    # Verify the exact same decisions on a full-dimensional perturbation
    # of each state. The largest and smallest block energies suffice.
    assert (2 * largest_flow) ** 2 < PASS_CAP
    for n, p in product(WIDTHS, repeat=2):
        for x, y in product(range(n + 1), range(p + 1)):
            left, right = F(2 * (n + x), 3), F(2 * (p + y), 3)
            center = left**2 + right**2 < PASS_CAP
            for direction in (-1, 1):
                shifted = (left + direction * n * FLOW_PERTURBATION) ** 2 + (
                    right + direction * p * FLOW_PERTURBATION
                ) ** 2
                assert (shifted < PASS_CAP) == center
    tables = []
    energy_numerator_cap = 9 * PASS_CAP
    for states in laws:
        rewards = {}
        for state in states:
            q = [F(v, 3 * size) for v in state]
            assert sum(q) == 1 and all(1 / v - 1 > 0 for v in q)
            for left, right in zip(q, q[1:]):
                actual = 1 / (1 - left * left / (1 + left) - right * right / (1 + right))
                assert actual < cap
        for i, left, right in product(range(size), (FREE, *WIDTHS), (FREE, *WIDTHS)):
            if i + max(1, right) > size or (i and i < max(1, left)):
                continue
            inner = int(right == DOUBLE)
            if inner:
                assert all(sum(state[i : i + 2]) ** 2 < 9 * PASS_CAP for state in states)
            crossing = 0
            if i and left and right:
                hits = sum(
                    (sum(state[i - left : i]) ** 2 + sum(state[i : i + right]) ** 2)
                    < energy_numerator_cap
                    for state in states
                )
                crossing = F(hits, len(states))
            rewards[i, left, right] = UNIT * (inner + crossing)
            assert int(rewards[i, left, right]) == rewards[i, left, right]
        tables.append({key: int(value) for key, value in rewards.items()})
    nominal = cap - F(3, 2 * size**2)
    assert nominal > 1
    actual = nominal / (1 - F(2, size**2) / (nominal + F(1, size)))
    lower = nominal / (1 - F(1, size**2) / nominal)
    assert lower < cap < actual
    return tables


def value(groups, tables):
    total = 0
    previous, end = FREE, 0
    for group in groups:
        start, width = group[0], len(group)
        total += tables[start, previous if end == start else FREE, width]
        previous, end = width, start + width
    return total


def best(size, budget, table):
    return max(
        (
            optimize_path(size, n, WIDTHS, lambda i, p, k: table.get((i, p, k), 0))[0]
            for n in range(budget + 1)
        )
    )


def verify(budget):
    laws = list(populations(budget))
    size = len(laws[0][0])
    t, u = enumerate_pressures_and_rewards(laws, budget)
    if budget in (2, 8):
        for ports in combinations(range(size), 3):
            assert sorted(tuple(s[j] for j in ports) for s in laws[0]) == sorted(
                tuple(s[j] for j in ports) for s in laws[1]
            )
    upper = UNIT * budget + (UNIT // 2) * (budget - 1)
    gap = 3 * (budget - 1)
    pooled = {key: v + u[key] for key, v in t.items()}
    assert best(size, budget, t) == best(size, budget, u) == upper
    assert best(size, budget, pooled) == 2 * (upper - gap)
    # An alternating placement along each positive train gives the fully
    # informed optimum. Mixing these two layouts attains the regret bound.
    modules = [
        tuple((i, i + 1) for i in range(start, start + 2 * budget, 2)) for start in (0, size // 2)
    ]
    assert sorted((value(modules[0], t), value(modules[1], t))) == [upper - 2 * gap, upper]
    assert [value(modules[0], t), value(modules[1], t)] == [value(modules[1], u), value(modules[0], u)]
    if budget % 2 == 0:
        across = tuple((i, i + 1) for i in range(size // 2 - budget, size // 2 + budget, 2))
        assert value(across, t) == value(across, u) == upper - gap
    count = sum(comb(n, p) * comb(size - p, n) for n in range(budget + 1) for p in range(n + 1))
    return budget, size, count, str(F(upper, UNIT)), str(F(gap, UNIT)), str(F(gap, upper))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "pair-budget.csv")
    args = parser.parse_args()
    write_rows(
        args.output,
        "budget ports feasible_layouts full_information_yield minimax_regret relative_regret",
        [verify(b) for b in (2, 3, 4, 8, 16, 32)],
    )
