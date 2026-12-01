"""Decision-focused validation for fixed and adaptive score acquisitions."""

from itertools import combinations, product
import math

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import ndtr

from wake_stats import OUT


def absolute_mean(mean, variance):
    # E|mean+sqrt(variance) Z|, including noiseless/information-free cases.
    scale = math.sqrt(max(variance, 0.0))
    if scale == 0:
        return abs(mean)
    standardized = mean / scale
    return scale * math.sqrt(2 / math.pi) * np.exp(-0.5 * standardized**2) + mean * (
        2 * ndtr(standardized) - 1
    )


def explained(cov, cross, choices):
    selected = np.array(choices)
    c = cross[selected]
    return float(c @ np.linalg.solve(cov[np.ix_(selected, selected)], c))


def check_gaussian(num, rng):
    p = int(rng.integers(3, 8))
    z = rng.normal(size=(p + 1, p + 1))
    joint = z @ z.T + 0.1 * np.eye(p + 1)
    v, cross, cov = joint[0, 0], joint[0, 1:], joint[1:, 1:]
    mean = float(rng.normal())
    sets = list(combinations(range(p), 2))
    fixed_value = max(absolute_mean(mean, explained(cov, cross, s)) for s in sets)
    adaptive = []
    for first in range(p):
        marginal_gain = explained(cov, cross, (first,))
        gains = [
            explained(cov, cross, (first, second)) - marginal_gain
            for second in range(p)
            if first != second
        ]

        def conditional_value(z):
            m = mean + np.sqrt(marginal_gain) * z
            return (
                max(absolute_mean(m, v2) for v2 in gains)
                * np.exp(-(z**2) / 2)
                / np.sqrt(2 * np.pi)
            )

        # Quadrature checks the value after maximizing over the next action
        # separately for each possible first reading.
        adaptive.append(quad(conditional_value, -12, 12, epsabs=1e-11)[0])
    expected_abs_gap = absolute_mean(mean, v)
    gap = abs(fixed_value - max(adaptive))
    np.testing.assert_allclose(fixed_value, max(adaptive), atol=5e-10)
    return dict(
        index=num,
        sensors=p,
        fixed_regret=(expected_abs_gap - fixed_value) / 2,
        adaptive_regret=(expected_abs_gap - max(adaptive)) / 2,
        absolute_discrepancy=gap,
    )


def stress_case():
    mixture = np.array(
        [
            [gap, mode - 1, *(gap * (j == mode) for j in range(3))]
            for mode, gap in product(range(3), (-1, 1))
        ]
    )
    relation = np.r_[0, np.ones(3)]
    gaussian = np.diag([2 / 3, 1 / 3, 1 / 3, 1 / 3])
    covariance = np.zeros((5, 5))
    covariance[1:, 1:] = gaussian
    covariance[0, 1:] = covariance[1:, 0] = gaussian @ relation
    covariance[0, 0] = relation @ gaussian @ relation
    np.testing.assert_allclose(mixture.mean(0), 0.0)
    np.testing.assert_allclose(mixture.T @ mixture / len(mixture), covariance)
    gap, sensor = mixture[:, 0], mixture[:, 1:]

    def bayes_errors(classes):
        return sum(min((gap[c] == 1).sum(), (gap[c] == -1).sum()) for c in classes)

    def partition(rows, indices):
        groups = {}
        for i in rows:
            groups.setdefault(tuple(sensor[i, indices]), []).append(i)
        return [np.array(x) for x in groups.values()]

    fixed = min(
        bayes_errors(partition(range(len(gap)), list(selected)))
        for selected in combinations(range(4), 2)
    ) / len(gap)
    adaptive = min(
        sum(
            min(
                bayes_errors(partition(case, [next_choice]))
                for next_choice in range(4)
                if next_choice != first
            )
            for case in partition(range(len(gap)), [first])
        )
        for first in range(4)
    ) / len(gap)
    np.testing.assert_allclose([fixed, adaptive], [1 / 6, 0])
    maximal_gain = max(
        explained(gaussian, gaussian @ relation, s) for s in combinations(range(4), 2)
    )
    gaussian_regret = (absolute_mean(0.0, 1.0) - absolute_mean(0.0, maximal_gain)) / 2
    return dict(
        fixed_regret=fixed,
        adaptive_regret=adaptive,
        matched_gaussian_fixed_and_adaptive_regret=gaussian_regret,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(62925)
    runs = pd.DataFrame(check_gaussian(i, rng) for i in range(20))
    runs.to_csv(OUT / "gaussian_allocation.csv", index=False)
    stress = stress_case()
    pd.DataFrame([stress]).to_csv(OUT / "gaussian_matched_mixture.csv", index=False)
    print("Largest quadrature discrepancy:", runs.absolute_discrepancy.max())
    print(stress)
