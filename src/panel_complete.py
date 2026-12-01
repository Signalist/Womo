"""Enumerate complete-window score and ranking risks for the benchmark priors."""

import numpy as np
import pandas as pd
from scipy.stats import betabinom, binom, hypergeom

from panel_minimax import design
from wake_stats import OUT


def check():
    rows = []
    for n in (2, 4, 6, 12, 24, 64, 256):
        for m in {1, n // 2, n - 1}:
            k = n - m
            c = k / (m * (n - 1))
            shrink = 1 / (1 + np.sqrt(c))
            upper = c * shrink**2

            counts = np.arange(m + 1)
            totals = np.arange(n + 1)
            sample_means = 2 * counts / m - 1
            population_means = 2 * totals / n - 1
            prob = hypergeom.pmf(counts, n, totals[:, None], m)
            pointwise_risk = (
                prob * (shrink * sample_means - population_means[:, None]) ** 2
            ).sum(axis=1)
            np.testing.assert_allclose(pointwise_risk, upper, atol=1e-12)

            unobserved = np.arange(k + 1)
            if k == 1:
                observed_prob = binom.pmf(counts, m, 0.5)
                conditional = np.tile([0.5, 0.5], (m + 1, 1))
            else:
                h = m * n * np.sqrt(c) / (k - m * np.sqrt(c))
                observed_prob = betabinom.pmf(counts, m, h / 2, h / 2)
                conditional = betabinom.pmf(
                    unobserved, k, h / 2 + counts[:, None], h / 2 + m - counts[:, None]
                )
            gaps = 2 * (counts[:, None] + unobserved) / n - 1
            posterior = (conditional * gaps).sum(axis=1)
            bayes_risk = observed_prob @ (
                conditional * (gaps - posterior[:, None]) ** 2
            ).sum(axis=1)
            np.testing.assert_allclose(posterior, shrink * sample_means, atol=2e-12)
            np.testing.assert_allclose(bayes_risk, upper, atol=2e-12)

            complete_prob = binom.pmf(counts, m, 0.5)[:, None] * binom.pmf(
                unobserved, k, 0.5
            )
            regret = (
                complete_prob * np.abs(gaps) * ((gaps > 0) != (counts[:, None] > m / 2))
            ).sum()
            half_difference = (
                np.sum(binom.pmf(totals, n, 0.5) * abs(2 * totals - n))
                - np.sum(binom.pmf(counts, m, 0.5) * abs(2 * counts - m))
            ) / (2 * n)
            np.testing.assert_allclose(regret, half_difference, atol=1e-13)

            for q in (0.01, 0.1, 0.6, 1.0):
                axis_mse, _ = design([1.0, q], n)
                full_mse = (1 + q * q) * upper
                if m <= n // 2:
                    assert full_mse > axis_mse
                rows.append(
                    dict(
                        n=n,
                        m=m,
                        q=q,
                        full_minimax_mse=full_mse,
                        axis_minimax_mse=axis_mse,
                        bayes_full_mse=(1 + q * q) * bayes_risk,
                        full_regret_lower=np.hypot(1, q) * regret,
                        axis_regret_upper=0.5 * np.sqrt(q / n),
                    )
                )
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "panel_complete.csv", index=False)
    print(len(results), "MSE and regret comparisons")


if __name__ == "__main__":
    check()
