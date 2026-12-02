"""Bound the best worst-report cost with hindsight placement on the inlet path."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from saigup_inlet import ROOT, read_source, strip
from saigup_layout_transfer import DOUBLE, SINGLE, PRIMARY, PRICE_LAYERS, STARTS, LocalScore, flow, write_rows
from saigup_meter_error import PairEnvelope, bounds, decisions, worst_report


def maximum_covered(shares, budget, kinds):
    """Maximize the mass covered by disjoint observed blocks."""
    m = len(shares)
    covered = np.zeros((m + 1, budget + 1))
    for end in range(1, m + 1):
        covered[end] = covered[end - 1]
        for width in kinds:
            if end >= width:
                covered[end, 1:] = np.maximum(
                    covered[end, 1:], covered[end - width, :-1] + shares[end - width : end].sum()
                )
    return covered[-1, -1]


def optimum(score, kinds):
    options = []
    for b in range(9):
        groups = score.optimize(b, kinds)
        count = score.count(groups)
        options.append((b + 1.5 * (score.m - 1 - count), b, groups, count))
    return min(options)


def small_check():
    m = 14
    q = np.arange(9.0, 9 + m)
    q /= sum(q)
    p0, r = 1.0, 0.4
    cap = p0 + 2 * r / m**2
    for kinds in ((SINGLE,), (SINGLE, DOUBLE)):
        blocks = [tuple(range(i, i + w)) for i in range(m) for w in kinds if i + w <= m]
        layouts = [g for g in combinations(blocks, 2) if len(set().union(*g)) == sum(map(len, g))]
        mass = max(sum(q[list(g)].sum() for g in gs) for gs in layouts)
        np.testing.assert_allclose(mass, maximum_covered(q, 2, kinds))
        for centered in (True, False):
            score = LocalScore(q, p0 / r, PRIMARY, centered)
            assert 1 - score.upper_factor * mass > np.sqrt(score.pass_energy)
            for gs in layouts:
                z = np.array([q[list(g)].sum() for g in gs])
                sharp = decisions(
                    PairEnvelope(m, gs), *bounds(z, PRIMARY, "relative", not centered), p0, r, cap
                )
                assert score.count(gs) == np.count_nonzero(sharp)


def audit(archive, out):
    small_check()
    rows = []
    with (ROOT / "saigup-priced-comparison.csv").open() as f:
        deploy = {
            (int(z["layer"]), int(z["strip"]), z["method"]): int(z["reports"])
            + 1.5 * (int(z["targets"]) - int(z["witnessed"]))
            for z in csv.DictReader(f)
        }
    for layer in PRICE_LAYERS:
        data = read_source(archive, layer)
        for start in STARTS:
            network = strip(*data, start)
            p, q = flow(network)
            m, r = network[4:]
            cap = p + 2 * r / m**2
            robust, center = (LocalScore(q, p / r, PRIMARY, centered) for centered in (False, True))
            for method, kinds in (("priced-direct", (SINGLE,)), ("priced-mixed", (SINGLE, DOUBLE))):
                mass = maximum_covered(q, 8, kinds)
                remainder = 1 - robust.upper_factor * mass
                qualifies = m - 8 * max(kinds) >= 3 and remainder >= np.sqrt(robust.pass_energy)
                center_cost, _, _, _ = optimum(center, kinds)
                uniform_cost, n, groups, count = optimum(robust, kinds)
                z = np.array([q[list(g)].sum() for g in groups])
                lower, attained, _ = worst_report(
                    z, PairEnvelope(m, groups), (p, r, cap), "relative", PRIMARY
                )
                guaranteed = int(np.count_nonzero(lower))
                assert guaranteed >= count
                upper = min(deploy[layer, start, method], n + 1.5 * (m - 1 - guaranteed))
                if qualifies:
                    assert guaranteed == count and center_cost <= upper <= uniform_cost
                rows.append(
                    (
                        layer,
                        start,
                        method,
                        m,
                        remainder,
                        np.sqrt(robust.pass_energy),
                        int(qualifies),
                        center_cost if qualifies else "",
                        upper,
                        uniform_cost,
                        deploy[layer, start, method],
                        n,
                        count,
                        guaranteed,
                        attained,
                        "|".join(",".join(map(str, g)) for g in groups),
                    )
                )
    write_rows(
        out,
        "layer strip method ports remainder_lower pass_flow gate best_cost_lower best_cost_upper local_guarantee_cost deployed_cost reports proxy_count full_guarantees witnessed oracle_groups",
        rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "saigup-layout-oracle.csv")
    args = p.parse_args()
    audit(args.archive, args.output)
