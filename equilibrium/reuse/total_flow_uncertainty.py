"""Check interval-total pressure trials and their sensitivity on frozen layouts."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from conservation_placement import panel, sections
from saigup_inlet import ROOT
from saigup_layout_transfer import PRIMARY, write_rows
from saigup_meter_error import bounds
from spe10_commission import M, TEST
from total_flow_envelope import TotalFlowEnvelope, pressure_verdict


TOLERANCES = (0, 0.0025, 0.005, 0.01, 0.025, 0.05)


def verify_extrema():
    rng = np.random.default_rng(20261202)
    checked = 0
    for m, groups in (
        (4, ()), (4, ((0,), (1, 2))), (4, ((0, 1), (2, 3))),
        (5, ((0,), (1,), (2,))), (5, ((0, 1), (2,), (3, 4))),
    ):
        group_matrix = np.zeros((len(groups), m))
        for i, group in enumerate(groups):
            group_matrix[i, list(group)] = 1
        envelope = TotalFlowEnvelope(m, groups)
        for _ in range(5):
            q = rng.dirichlet(np.ones(m))
            total_lo, total_hi = 1 - rng.uniform(0.01, 0.19), 1 + rng.uniform(0.01, 0.19)
            lo, hi = bounds(group_matrix @ q, rng.uniform(0.01, 0.14), "relative", True)
            low, high = (x[0] for x in envelope.ratios(lo, hi, total_lo, total_hi))
            upper_matrix = np.r_[group_matrix, -group_matrix, np.ones((1, m)), -np.ones((1, m)), -np.eye(m)]
            upper_values = np.r_[hi, -lo, total_hi, -total_lo, np.zeros(m)]
            vertices = []
            for indices in combinations(range(len(upper_values)), m):
                rows = list(indices)
                matrix = upper_matrix[rows]
                if abs(np.linalg.det(matrix)) < 0.5:
                    continue
                point = np.linalg.solve(matrix, upper_values[rows])
                if np.all(upper_matrix @ point <= upper_values + 1e-10):
                    vertices.append(point)
            vertices = np.array(vertices)
            v = vertices**2
            exact_maximum = np.max((v[:, :-1] + v[:, 1:]) / vertices.sum(axis=1)[:, None], axis=0)
            np.testing.assert_allclose(high, exact_maximum, rtol=0, atol=1e-10)
            constraints = LinearConstraint(upper_matrix, -np.inf, upper_values)
            for j in range(m - 1):
                weight = np.zeros(m)
                weight[j:j+2] = 1

                def f(state):
                    return (state**2 @ weight) / state.sum()

                def gradient(state):
                    total = state.sum()
                    return (2 * state * weight - f(state)) / total

                optimum = minimize(f, q, jac=gradient, constraints=[constraints], method="SLSQP",
                                   options={"ftol": 1e-13, "maxiter": 100})
                assert optimum.success and np.all(upper_matrix @ optimum.x <= upper_values + 1e-9)
                np.testing.assert_allclose(low[j], optimum.fun, rtol=0, atol=2e-10)
                checked += 1
    print(f"Verified both endpoints against full flow coordinates on {checked} targets.")


def run(archive, out):
    records = json.loads((ROOT / "conservation-placement-lock.json").read_text())
    locked = {(r["cohort"], r["family"], r["section"]): r for r in records}
    with (ROOT / "conservation-placement-settings.csv").open() as f:
        previous = {(r["cohort"], r["family"], r["section"], r["rule"], r["banks"]): int(r["full"])
                    for r in csv.DictReader(f)}
    summary, settings, changes = defaultdict(lambda: np.zeros(4, dtype=int)), [], []
    for key, make_net, dense, truth in sections(archive, locked, references=True):
        p, q, r = panel(make_net, TEST)
        cap = p + 2 * r / M**2
        banks = ["-".join(map(str, b)) for b in TEST]
        reference = np.array([[truth[key[2], bank][j] for j in range(M-1)] for bank in banks])
        labels = reference[:, :, 0]
        np.testing.assert_allclose(np.broadcast_to(cap[:, None], labels.shape), reference[:, :, 2], rtol=2e-8)
        selected = tuple(map(tuple, locked[key]["selected"]))
        solved = {}
        for rule, layout in (("original", dense), ("selected", selected)):
            if layout not in solved:
                values = np.stack([q[:, list(g)].sum(axis=1) for g in layout], axis=1) if layout else q[:, :0]
                envelope = TotalFlowEnvelope(M, layout)
                low, high = bounds(values, PRIMARY, "relative", True)
                steps = []
                for tolerance in TOLERANCES:
                    factor = (1 + tolerance) / (1 - tolerance)
                    energies = envelope.ratios(low, high, 1 / factor, factor)
                    if tolerance == 0:
                        np.testing.assert_allclose(energies, envelope.energy(low, high), rtol=0, atol=3e-11)
                    else:
                        assert np.all(energies[0] <= steps[-1][0][0] + 3e-11)
                        assert np.all(energies[1] >= steps[-1][0][1] - 3e-11)
                    verdict = pressure_verdict(energies, p[:, None], r[:, None], cap[:, None])
                    assert np.all((verdict == 0) | (verdict == labels))
                    if tolerance:
                        assert np.all((verdict == 0) | (verdict == steps[-1][1]))
                    steps.append((energies, verdict))
                solved[layout] = steps
            steps = solved[layout]
            assert [np.count_nonzero(row) for row in steps[0][1]] == [
                previous[(*key, rule, bank)] for bank in banks
            ]
            for tolerance, (energies, verdict) in zip(TOLERANCES, steps, strict=True):
                for i, bank in enumerate(banks):
                    passes, rejects = (np.count_nonzero(verdict[i] == label) for label in (1, -1))
                    output = (*key, rule, tolerance, bank, len(layout), passes, rejects)
                    settings.append(output)
                    summary[key[:2] + (rule, tolerance)] += [len(layout), passes, rejects, M-1]
                    for j in np.flatnonzero(steps[0][1][i] != verdict[i]):
                        changes.append((*key, rule, tolerance, bank, j, int(labels[i, j]), reference[i, j, 1],
                                        cap[i], energies[0][i, j], energies[1][i, j]))
    totals = []
    for (cohort, family, rule, tolerance), (meters, passes, rejects, total) in summary.items():
        totals.append((cohort, family, rule, tolerance, meters, passes, rejects,
                       meters + 1.5 * (total - passes - rejects)))
    write_rows(out / "total-flow-uncertainty-summary.csv",
               "cohort family rule total_tolerance reports certified_pass certified_reject online_cost_upper", totals)
    write_rows(out / "total-flow-uncertainty-settings.csv",
               "cohort family section rule total_tolerance banks meters certified_pass certified_reject", settings)
    write_rows(out / "total-flow-uncertainty-differences.csv",
               "cohort family section rule total_tolerance banks target independent_label independent_pressure cap "
               "energy_lower energy_upper", changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    verify_extrema()
    run(args.archive, args.output)
