"""Post-hoc audit of the sharp squared-flow envelope for disjoint meter groups."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from saigup_inlet import ROOT, fixed_flux, layouts, read_source, strip


def mass_range(target, blocks, lower, upper):
    forced = [i for i, block in enumerate(blocks) if block <= target]
    possible = [i for i, block in enumerate(blocks) if block & target]
    low = max(sum(lower[i] for i in forced), 1 - sum(upper[i] for i in range(len(blocks)) if i not in forced))
    high = min(
        sum(upper[i] for i in possible), 1 - sum(lower[i] for i in range(len(blocks)) if i not in possible)
    )
    return max(0.0, low), min(1.0, high)


def pair_projection(m, groups, values, error, j):
    blocks = list(map(set, groups))
    lower = list(np.maximum(0.0, np.array(values) - error))
    upper = list(np.minimum(1.0, np.array(values) + error))
    rest = set(range(m)).difference(*blocks)
    if rest:
        blocks.append(rest)
        lower.append(0.0)
        upper.append(1.0)
    return tuple(mass_range(s, blocks, lower, upper) for s in ({j}, {j + 1}, {j, j + 1}))


def squared_range(bounds):
    (lx, ux), (ly, uy), (ls, us) = bounds

    def split(s):
        left, right = max(lx, s - uy), min(ux, s - ly)
        assert left <= right + 1e-11
        return left, right

    s = max(ls, lx + ly)
    x = np.clip(s / 2, *split(s))
    low = x * x + (s - x) ** 2
    s = min(us, ux + uy)
    high = max(x * x + (s - x) ** 2 for x in split(s))
    return low, high


def verify_projection():
    m = 11
    q = np.arange(1, m + 1, dtype=float)
    q /= q.sum()
    eps = 0.001
    normals = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)])
    for groups in layouts(m).values():
        y = [sum(q[list(group)]) for group in groups]
        matrix = np.array([[i in group for i in range(m)] for group in groups], dtype=float).reshape(-1, m)
        for j in range(m - 1):
            bounds = pair_projection(m, groups, y, eps, j)
            rhs = np.array([v for lo, hi in bounds for v in (hi, -lo)])
            # Every projected vertex must extend to a feasible full flow.
            vertices = []
            for pair in combinations(range(6), 2):
                mat = normals[list(pair)]
                if abs(np.linalg.det(mat)) < 0.5:
                    continue
                vertex = np.linalg.solve(mat, rhs[list(pair)])
                if np.any(normals @ vertex > rhs + 1e-10):
                    continue
                fit = linprog(
                    np.zeros(m),
                    A_ub=np.r_[matrix, -matrix],
                    b_ub=np.r_[np.array(y) + eps, -np.array(y) + eps],
                    A_eq=np.vstack([np.ones(m), np.eye(m)[[j, j + 1]]]),
                    b_eq=np.r_[1, vertex],
                    method="highs",
                )
                assert fit.success
                vertices.append(vertex)
            low, high = squared_range(bounds)
            np.testing.assert_allclose(high, max(v @ v for v in vertices), atol=1e-10)
            assert low <= q[j : j + 2] @ q[j : j + 2] <= high + 1e-12


def audit(archive, decisions, out):
    verify_projection()
    source_data = read_source(archive)
    with decisions.open() as f:
        rows = list(csv.DictReader(f))
    summary = []
    for start in (0, 30, 60, 90):
        a, b, g, src, m, r = strip(*source_data, start)
        h, _ = fixed_flux(a, b, g, src)
        p0 = h[src]
        q = (p0 - h[b[:m]]) / r
        for method, groups in layouts(m).items():
            values = [sum(q[list(group)]) for group in groups]
            for j in range(m - 1):
                elo, ehi = squared_range(pair_projection(m, groups, values, 1 / 6400, j))
                low, high = p0 / (1 - r * elo / (2 * p0)), p0 + r * ehi
                selected = [
                    x
                    for x in rows
                    if int(x["strip"]) == start and int(x["port"]) == j and x["method"] == method
                ]
                assert len(selected) == 3
                for row in selected:
                    cap, actual = float(row["cap"]), float(row["true_pressure"])
                    assert low <= actual + 2e-8 * p0 and actual <= high + 2e-8 * p0
                    initial = 1 if high < cap - 2e-9 * p0 else -1 if low > cap + 2e-9 * p0 else 0
                    assert not initial or initial == int(row["final"])
                    old = int(row["initial"])
                    assert not old or old == initial
                    summary.append((start, j, row["scale"], method, elo, ehi, old, initial))
    with out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("strip port scale method min_squared_flow max_squared_flow frozen sharp".split())
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--decisions", type=Path, default=ROOT / "saigup-pair-decisions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "saigup-pair-envelope.csv")
    args = parser.parse_args()
    audit(args.archive, args.decisions, args.output)
