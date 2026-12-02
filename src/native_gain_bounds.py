"""Check the compact allocation program against all interval vertices."""
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

RESULT = Path("results/icml/native_gain_bounds.json")


def optimal_ratio(lower, upper, budget, enumerate_box=False):
    n = len(lower)
    # Variables are the n inclusion probabilities, the ratio, and (in the
    # compact formulation) a free threshold and n nonnegative excesses.
    size = n + 1 if enumerate_box else 2*n + 2
    objective = np.zeros(size)
    objective[n] = -1
    inclusion = np.zeros(size)
    inclusion[:n] = 1
    bounds = [(0, 1)]*(n + 1)
    rows = []
    if enumerate_box:
        for vertex in product(*zip(lower, upper)):
            row = np.zeros(size)
            row[:n] = -np.asarray(vertex)
            row[n] = sum(sorted(vertex)[-budget:])
            rows.append(row)
    else:
        bounds += [(None, None)] + [(0, None)]*n
        row = np.zeros(size)
        row[:n] = -lower
        row[n + 1] = budget
        row[n + 2:] = 1
        rows.append(row)
        for i in range(n):
            for end in (lower[i], upper[i]):
                row = np.zeros(size)
                row[i] = lower[i] - end
                row[n] = end
                row[n + 1] = row[n + 2 + i] = -1
                rows.append(row)
    result = linprog(objective, A_ub=rows, b_ub=np.zeros(len(rows)),
                     A_eq=[inclusion], b_eq=[budget], bounds=bounds)
    if not result.success:
        raise ValueError(result.message)
    return -result.fun


def main():
    rng = np.random.default_rng(18934)
    discrepancies = []
    for n in range(2, 9):
        for budget in range(1, n + 1):
            for _ in range(3):
                lower = rng.integers(0, 5, n).astype(float)
                upper = lower + rng.integers(0, 10, n)
                upper[0] += 1
                compact = optimal_ratio(lower, upper, budget)
                vertices = optimal_ratio(lower, upper, budget, enumerate_box=True)
                discrepancies.append(abs(compact - vertices))
                assert compact >= budget/n - 1e-8
    sharp = optimal_ratio(np.array([0.5, 0.]), np.array([0.5, 1.]), 1)
    assert abs(sharp - 2/3) < 1e-10 and max(discrepancies) < 1e-8
    RESULT.write_text(json.dumps(dict(box_comparisons=len(discrepancies),
                                      largest_ratio_difference=max(discrepancies),
                                      two_window_ratio=sharp), indent=2) + "\n")


if __name__ == "__main__":
    main()
