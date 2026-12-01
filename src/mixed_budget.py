"""Check noiseless fixed-direction verification under an exact panel budget."""

from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize_scalar

from wake_stats import OUT


def lower(spectrum, n, per_window=1):
    """Lower bound for n times the mean-score risk of an unbiased rule."""
    spectrum = np.asarray(spectrum, dtype=float)
    r = len(spectrum)
    energy = spectrum.sum() ** 2 / per_window - spectrum @ spectrum
    return energy / (r * (r + 1) / 2 - 1 / n)


def flat_shrink(r, n, bound):
    return 1 / (1 + np.sqrt(bound / (n * r)))


def marked_rate(n, p, q):
    return 2 * (1 - 1 / n) * lower([p, q], n) / (p + q) ** 2


def even_counts(n, rate, uncorrelated):
    """Support of a random even count of windows with an altered read budget."""
    largest = 2 * (n // 2)
    mean = n * rate
    extremes = {0: 1 - mean / largest, largest: mean / largest}
    if not uncorrelated:
        return extremes

    # A mixture of the minimal-variance rounding law and the maximal-variance
    # two-point law can match the variance of independent Bernoulli marks.
    left = 2 * int(mean // 2)
    right = left + 2
    low = {left: (right - mean) / 2, right: (mean - left) / 2}
    smallest = (mean - left) * (right - mean)
    maximum = mean * (largest - mean)
    variance = mean * (1 - rate)
    if np.isclose(maximum, smallest):
        np.testing.assert_allclose(variance, smallest, atol=1e-12)
        return low
    u = (variance - smallest) / (maximum - smallest)
    if not -1e-12 <= u <= 1 + 1e-12:
        raise ValueError("The even count cannot have uncorrelated marks")
    u = np.clip(u, 0, 1)
    return {
        k: (1 - u) * low.get(k, 0) + u * extremes.get(k, 0)
        for k in sorted(low.keys() | extremes.keys())
    }


def rank_one_options(n, p, q):
    """Finite realizations of the rank-one law in a matched rank-two panel."""
    rate = marked_rate(n, p, q)
    trace = p + q
    mean_offset = (p - q) / (trace * (1 - rate))
    oblique = np.sqrt([(1 + mean_offset) / 2, (1 - mean_offset) / 2])
    maximum_offdiag = (1 - rate) * trace**2 * (1 - mean_offset**2) / 2
    oblique_mass = lower([p, q], n) / maximum_offdiag
    assert 0 <= oblique_mass <= 1
    axes = np.array([[1.0, 0.0], [0.0, 1.0], oblique, oblique * [1, -1]])
    probs = np.array(
        [
            (1 - oblique_mass) * (1 + mean_offset) / 2,
            (1 - oblique_mass) * (1 - mean_offset) / 2,
            oblique_mass / 2,
            oblique_mass / 2,
        ]
    )
    return probs, trace * axes[:, :, None] * axes[:, None, :]


def exhaustive(n, p, q):
    """Enumerate physical sketches and the entire joint error covariance."""
    import math

    rate = marked_rate(n, p, q)
    totals = even_counts(n, rate, uncorrelated=p != q)
    probs, one = rank_one_options(n, p, q)
    target = np.diag([p, q]).ravel()
    window_set = tuple(range(n))
    both = (p + q) * np.eye(2).ravel()
    sum_w, mean = 0.0, np.zeros(4 * n)
    second = np.zeros((4 * n, 4 * n))
    for total, mass in totals.items():
        if mass == 0:
            continue
        for marked in combinations(window_set, total):
            single = sorted(set(window_set) - set(marked))
            for doubled in combinations(marked, total // 2):
                schedule = np.zeros((n, 4))
                schedule[list(doubled)] = both
                outcome_mass = mass / (
                    math.comb(n, total) * math.comb(total, total // 2)
                )
                for options in product(range(len(one)), repeat=len(single)):
                    kept = np.array(options, dtype=int)
                    w = outcome_mass * np.prod(probs[kept])
                    schedule[single] = one[kept].reshape(len(single), 4)
                    err = (schedule - target).ravel()
                    sum_w += w
                    mean += w * err
                    second += w * np.outer(err, err)
    np.testing.assert_allclose(sum_w, 1.0, atol=1e-12)
    np.testing.assert_allclose(mean, 0.0, atol=2e-12)
    trace = np.eye(2).ravel() / np.sqrt(2)
    transpose = np.eye(4)[[0, 2, 1, 3]]
    sym = (np.eye(4) + transpose) / 2
    expected = lower([p, q], n) * (
        np.kron(np.eye(n), sym)
        - np.kron(np.full((n, n), 1 / n), np.outer(trace, trace))
    )
    np.testing.assert_allclose(second, expected, atol=2e-12)
    return float(np.max(np.abs(second - expected)))


def scalar_lp(r, n, b, energy):
    """Solve the lower moment relaxation on trace and traceless directions."""
    # Variables are marginal traceless variance, orthogonal-trace variance,
    # common-trace variance, and n times risk. Flat unbiasedness is fixed.
    d = r * (r + 1) / 2 - 1
    rows = [
        [-d, -(n - 1) / n, (r / b - 1) / n, 0.0],
        [1.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0, -1.0],
    ]
    bounds = [-energy, 0.0, 0.0]
    if n % 2 == 0:
        rows.append([0.0, 1.0, 0.0, -1.0])
        bounds.append(0.0)
    else:
        rows += [[1 / n, (n - 1) / n, 0.0, -1.0], [0.0, 1 - 1 / n**2, 1 / n**2, -1.0]]
        bounds += [0.0, 0.0]
    result = linprog([0.0, 0.0, 0.0, 1.0], A_ub=rows, b_ub=bounds, method="highs")
    if not result.success:
        raise ValueError(result.message)
    return float(result.fun)


def higher_projector_check(r, k, rng):
    """Estimate conditional projector moments using random orthonormal frames."""
    q, _ = np.linalg.qr(rng.standard_normal((80000, r, k)))
    p = q @ q.transpose(0, 2, 1)
    diag = (p[:, 0, 0] - p[:, 1, 1]) / np.sqrt(2)
    oblique = (p[:, 0, 1] + p[:, 1, 0]) / np.sqrt(2)
    expected_mean = k / r
    expected_variance = (k - k * k / r) / (r * (r + 1) / 2 - 1)
    mu = p.mean(axis=0)
    np.testing.assert_allclose(mu, expected_mean * np.eye(r), atol=0.006)
    observed = np.array([np.mean(diag**2), np.mean(oblique**2)])
    np.testing.assert_allclose(observed, expected_variance, atol=0.002)
    np.testing.assert_allclose(p[:100] @ p[:100], p[:100], atol=1e-14)
    np.testing.assert_allclose(np.trace(p[:100], axis1=1, axis2=2), k, atol=1e-14)
    return max(
        np.max(abs(mu - expected_mean * np.eye(r))),
        np.max(abs(observed - expected_variance)),
    )


def noisy_flat_check(r, n, b, bound, sigma):
    """Check the optimal shrink against direct minimization of the risk."""
    bias_coefficient = n * r
    noise_coefficient = sigma**2 * r**2 / b
    alpha = min(
        flat_shrink(r, n, bound),
        bias_coefficient / (bias_coefficient + noise_coefficient),
    )

    def risk(decoder_scale):
        return (
            max(bound * decoder_scale**2, bias_coefficient * (1 - decoder_scale) ** 2)
            + noise_coefficient * decoder_scale**2
        )

    numeric = minimize_scalar(
        risk, bounds=(0, 1), method="bounded", options={"xatol": 2e-13}
    )
    optimum = risk(alpha)
    np.testing.assert_allclose(numeric.fun, optimum, atol=2e-7, rtol=1e-7)
    return optimum, abs(numeric.fun - optimum)


def main():
    panels = (2, 3, 4, 5, 6, 8, 16, 32, 64, 128, 256)
    ratios = (0.005, 0.025, 0.1, 0.2, 0.4, 0.7, 1.0)
    audits = []
    rows = []
    for n, q in product(panels, ratios):
        bound = lower([1.0, q], n)
        lp = scalar_lp(2, n, 1, 2 * q)
        np.testing.assert_allclose(lp, bound, atol=1e-12)
        rate = marked_rate(n, 1.0, q)
        signful = rate >= 1 / (n - 1)
        if signful or q == 1:
            law = even_counts(n, rate, uncorrelated=signful)
            counts, prob = np.array(list(law.items())).T
            np.testing.assert_allclose(prob.sum(), 1.0)
            np.testing.assert_allclose(counts @ prob, n * rate)
            if signful:
                np.testing.assert_allclose(
                    ((counts - n * rate) ** 2) @ prob, n * rate * (1 - rate)
                )
            rank_one_options(n, 1.0, q)
        rows.append(
            dict(
                n=n,
                ratio=q,
                hard_lower=bound,
                optimal_verified=signful or q == 1,
                fixed=q,
                lp=lp,
                marked_rate=rate,
            )
        )
    for n, p, q in [(2, 1, 1), (3, 1, 1), (4, 1, 1), (5, 1, 0.7), (6, 1, 0.4)]:
        audits.append(
            dict(n=n, p=p, q=q, largest_covariance_discrepancy=exhaustive(n, p, q))
        )

    rng = np.random.default_rng(48820)
    projections = {}
    flat_rows = []
    noise_rows = []
    for r, n in product((3, 4, 7), (3, 8, 32)):
        for b in (1, r - 1):
            bound = lower(np.ones(r), n, b)
            energy = r * (r / b - 1)
            np.testing.assert_allclose(bound, scalar_lp(r, n, b, energy), atol=1e-12)
            gamma = bound * (1 - 1 / n)
            spread = b * b / r * gamma
            assert 0 <= spread <= 2 * (n // 2) / n
            for k in (b - 1, b, b + 1):
                if k not in (0, r) and (r, k) not in projections:
                    projections[r, k] = higher_projector_check(r, k, rng)
            tau = (energy - gamma) / (r * (r + 1) / 2 - 1)
            shrink = flat_shrink(r, n, bound)
            np.testing.assert_allclose(
                [tau, shrink**2 * bound], [bound, n * r * (1 - shrink) ** 2]
            )
            flat_rows.append(
                dict(
                    r=r,
                    n=n,
                    b=b,
                    unbiased=bound,
                    biased=shrink**2 * bound,
                    fixed_unbiased=energy / (r * (r + 1) / 2 - 1),
                    rank_variance=spread,
                )
            )
            for sigma in (0, 0.05, 0.2, 1.0, 3.0):
                risk, diff = noisy_flat_check(r, n, b, bound, sigma)
                noise_rows.append(
                    dict(
                        rank=r,
                        n=n,
                        per_window=b,
                        sigma=sigma,
                        biased=risk,
                        scalar_discrepancy=diff,
                    )
                )
    pd.DataFrame(noise_rows).to_csv(OUT / "mixed_budget_noise.csv", index=False)
    print(
        "Largest noisy scalar discrepancy:",
        max(row["scalar_discrepancy"] for row in noise_rows),
    )
    pd.DataFrame(rows).to_csv(OUT / "mixed_budget_ranktwo.csv", index=False)
    pd.DataFrame(flat_rows).to_csv(OUT / "mixed_budget_flat.csv", index=False)
    pd.DataFrame(audits).to_csv(OUT / "mixed_budget_enumerated.csv", index=False)
    pd.DataFrame(
        [
            dict(rank=r, purchased=k, largest_mc_discrepancy=v)
            for (r, k), v in projections.items()
        ]
    ).to_csv(OUT / "mixed_budget_projector_mc.csv", index=False)
    print("Moment LPs:", len(rows) + len(flat_rows))
    print(
        "Largest full covariance discrepancy:",
        max(row["largest_covariance_discrepancy"] for row in audits),
    )
    print(
        "Largest independent projector Monte Carlo discrepancy:",
        max(projections.values()),
    )


if __name__ == "__main__":
    main()
