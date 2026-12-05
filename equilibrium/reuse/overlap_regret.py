"""Tighten local calibration bounds by conditioning on common observations."""

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import partial
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from aquifer_commission import plates
from commission_information import crossing_bounds, placement_value
from precision_placement import windows
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from spe10_commission import M, PLATES, TRAIN, assemble_plate, choose, fields, network, table


def conditioned_bounds(left, right, keys):
    """Bound a threshold count over pairings retaining the common key."""
    groups = defaultdict(lambda: ([], []))
    for x, y, key in zip(left, right, keys, strict=True):
        a, b = groups[key]
        a.append(x)
        b.append(y)
    lower = upper = singleton = 0
    for a, b in groups.values():
        lo, hi = crossing_bounds(a, b)
        lower += lo
        upper += hi
        singleton += len(a) == 1
    return lower, upper, singleton


def rational_certificate(matrix, totals, objective, solution, states):
    """Recover and check exact primal and dual certificates for the witness."""
    mass = [Fraction(float(v)).limit_denominator(10000) for v in solution.x]
    potential = [Fraction(float(v)).limit_denominator(10000) for v in solution.eqlin.marginals]
    assert all(x >= 0 for x in mass)
    for row, total in zip(matrix, totals, strict=True):
        assert sum(x for active, x in zip(row, mass, strict=True) if active) == int(total)
    for col, value in zip(matrix.T, objective, strict=True):
        assert sum(y for active, y in zip(col, potential, strict=True) if active) <= int(value)
    primal = sum(x * int(value) for x, value in zip(mass, objective, strict=True))
    dual = sum(y * int(value) for y, value in zip(potential, totals, strict=True))
    assert primal == dual
    return {
        "maximum": str(-primal / sum(mass)),
        "primal": {"".join(map(str, s)): str(x) for s, x in zip(states, mass, strict=True) if x},
        "dual": {str(i): str(y) for i, y in enumerate(potential) if y},
    }


def verify_global(out):
    states = np.array(list(product((0, 1), repeat=6)))
    alphabet = tuple(product((0, 1), repeat=3))
    counts = np.array([
        np.all(states[:, i:i+3] == word, axis=1)
        for i in range(4) for word in alphabet
    ])
    thresholds = (3, 4, 4)
    left = states[:, :3] + 2 * states[:, 1:4]
    right = 3 * states[:, 2:5] + states[:, 3:]
    score = (left + right < thresholds).astype(int)
    sign_vectors = np.array(list(product((-1, 0, 1), repeat=3)))
    fixtures = [
        (str(i), np.random.default_rng(i).integers(1, 6, len(states)))
        for i in range(20261205, 20261210)
    ]
    fixed_sum = states.sum(axis=1) == 3
    fixtures.append(("fixed-sum-three", fixed_sum.astype(int)))
    rows, witness = [], {}
    for fixture, weights in fixtures:
        source = np.repeat(np.arange(len(states)), weights)
        extrema = [
            conditioned_bounds(
                left[source, j], [(x, threshold) for x in right[source, j]],
                map(tuple, states[source, j+1:j+3]),
            )[:2]
            for j, threshold in enumerate(thresholds)
        ]
        low, high = np.array(extrema).T
        b = counts @ weights
        for signed in sign_vectors:
            objective = -(score @ signed)
            relaxed = linprog(objective, A_eq=counts, b_eq=b, bounds=(0, None), method="highs")
            predicted = np.where(signed > 0, signed * high, signed * low).sum()
            assert relaxed.success
            np.testing.assert_allclose(-relaxed.fun, predicted, rtol=0, atol=1e-8)
            physical = ""
            if fixture == "fixed-sum-three":
                exact = linprog(
                    objective[fixed_sum], A_eq=counts[:, fixed_sum], b_eq=b, bounds=(0, None), method="highs",
                )
                assert exact.success and -exact.fun <= predicted + 1e-8
                physical = -exact.fun / sum(weights)
                if signed.tolist() == [1, -1, 1]:
                    witness = {
                        "triple_masses": b.tolist(),
                        "relaxed": rational_certificate(counts, b, objective, relaxed, states),
                        "fixed_total": rational_certificate(
                            counts[:, fixed_sum], b, objective[fixed_sum], exact, states[fixed_sum],
                        ),
                    }
                    assert witness["relaxed"]["maximum"] == "13/20"
                    assert witness["fixed_total"]["maximum"] == "7/20"
            rows.append((fixture, *signed, predicted / sum(weights), -relaxed.fun / sum(weights), physical))
    write_rows(out / "overlap-regret-lp.csv",
               "fixture sign1 sign2 sign3 conditional_bound global_lp fixed_total_lp", rows)
    (out / "overlap-regret-witness.json").write_text(json.dumps(witness, indent=1) + "\n")


def sections(archive):
    raw = fields(archive)
    for plate in PLATES:
        yield "original", "SPE10", str(plate[0]), partial(network, raw, plate)
    for family, name, gx, gy in plates():
        yield "original", family, name, partial(assemble_plate, gx, gy)
    for family, name, make_net in windows(archive):
        yield "new-window", family, name, make_net


def worst_regret(low, high, layout, n):
    favorable = high.copy()
    for g, h in zip(layout, layout[1:]):
        if len(g) == len(h) == 2 and g[-1] + 1 == h[0]:
            i = h[0]
            favorable[i, DOUBLE, DOUBLE] = low[i, DOUBLE, DOUBLE]
    rival = choose(favorable, n, (SINGLE, DOUBLE))
    return (placement_value(favorable, rival, n) - placement_value(low, layout, n)) / (2 * n)


def run(archive, out):
    variants = ("unconditional", "pressure-code", "overlap-codes")
    details, rows = [], []
    n = len(TRAIN)
    for cohort, family, name, make_net in sections(archive):
        prefix = (cohort, family, name)
        scores, ratios = [], []
        for banks in TRAIN:
            net = make_net(banks)
            p, q = flow(net)
            ratios.append(p / net[-1])
            scores.append(LocalScore(q, ratios[-1], PRIMARY))
        assert len(scores) == n
        public_pressure = np.floor(16 * np.log2(ratios)).astype(int)
        flow_codes = np.floor(4 * M * np.array([s.shares for s in scores])).astype(int)
        base = sum(table(s, range(M-1), include_four=False) for s in scores)
        full = sum(table(s, range(M-1)) for s in scores)
        lower = np.repeat(base[None], len(variants), axis=0)
        upper = lower.copy()
        width_sum = np.zeros(len(variants), dtype=int)
        singletons = width_sum.copy()
        for i in range(2, M-1):
            left = [s.block(i-2, DOUBLE)[0][1] for s in scores]
            right = [(s.block(i, DOUBLE)[0][1], s.pass_energy) for s in scores]
            tags = (
                (0,) * n, public_pressure, map(tuple, np.column_stack((public_pressure, flow_codes[:, i-1:i+1]))),
            )
            exact = full[i, DOUBLE, DOUBLE] - base[i, DOUBLE, DOUBLE]
            last = 0, n
            for j, keys in enumerate(tags):
                lo, hi, single = conditioned_bounds(left, right, keys)
                assert last[0] <= lo <= exact <= hi <= last[1]
                last = lo, hi
                lower[j, i, DOUBLE, DOUBLE] += lo
                upper[j, i, DOUBLE, DOUBLE] += hi
                width_sum[j] += hi - lo
                singletons[j] += single
                details.append((*prefix, i, variants[j], lo, hi, exact, single, n))
        layout = choose(lower[0], n, (SINGLE, DOUBLE))
        oracle = choose(full, n, (SINGLE, DOUBLE))
        actual = (placement_value(full, oracle, n) - placement_value(full, layout, n)) / (2 * n)
        bound = np.inf
        layout_text = "|".join(",".join(map(str, g)) for g in layout)
        for j, variant in enumerate(variants):
            new_bound = worst_regret(lower[j], upper[j], layout, n)
            assert 0 <= actual <= new_bound <= bound
            bound = new_bound
            rows.append((*prefix, variant, actual, bound, width_sum[j], singletons[j], (M-3)*n, layout_text))
    write_rows(out / "overlap-regret-crossings.csv",
               "cohort family section boundary tag pass_lower pass_upper pass_actual singleton_rows total_rows",
               details)
    write_rows(out / "overlap-regret-layouts.csv",
               "cohort family section tag actual_regret regret_bound summed_interval_width singleton_rows "
               "total_rows layout", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    verify_global(args.output)
    run(args.archive, args.output)
