"""Audit the multi-population sample lower bound for freely placed pair meters."""

import argparse
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from pair_budget import WIDTHS, best
from pair_exact import check_local_thresholds
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, FREE, write_rows


BASE = F(5, 16)


def audit(budget, modules, bias):
    length = 8 * max(4, (budget + 1) // 2)
    ports = length * modules
    check_local_thresholds(ports)
    favored_gain = 3 * bias / 16
    scale = 16 * bias.denominator
    baseline = budget + (budget - 1) * BASE
    maximum = baseline + (budget - 1) * favored_gain
    rows = []
    for favored in range(modules):
        rewards, residual = {}, {}
        for i, p, q in product(range(ports), (FREE, *WIDTHS), (FREE, *WIDTHS)):
            if i + max(1, q) > ports or (i and i < max(1, p)):
                continue
            chance = 0
            charge = 0
            if i and p and q:
                if p == q == DOUBLE:
                    chance = BASE
                    if (i - 2) // length == favored == (i + 1) // length:
                        flipped = sum(j % length >= length // 2 for j in range(i - 2, i + 2)) % 2
                        chance += favored_gain * (-1 if flipped else 1)
                        charge = favored_gain if not flipped else 0
                else:
                    chance = F(3, 4) if DOUBLE in (p, q) else 1
            contribution = int(q == DOUBLE) + chance
            key = (i, p, q)
            rewards[key] = int(scale * contribution)
            residual[key] = int(scale * (contribution - charge))
            assert rewards[key] == scale * contribution
            assert residual[key] == scale * (contribution - charge)
        assert best(ports, budget, rewards) == scale * maximum
        assert best(ports, budget, residual) == scale * baseline
        rows.append(
            (
                budget,
                modules,
                ports,
                str(bias),
                favored,
                str(maximum),
                str(baseline),
                str(favored_gain * (budget - 1) / 2),
            )
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "commission-module-bound.csv")
    args = p.parse_args()
    rows = []
    for b, k, l in ((2, 4, F(1, 2)), (4, 8, F(1, 4)), (8, 4, F(1, 8)), (8, 16, F(1, 2))):
        rows.extend(audit(b, k, l))
    write_rows(
        args.output,
        "budget hypotheses ports bias favored full_information_yield uniform_baseline unique_module_tolerance",
        rows,
    )
