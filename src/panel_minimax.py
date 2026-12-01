"""Exact rank-two minimax law for independent repeats of a fixed-direction measurement."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from itertools import product

from channel_spectrum import finite_atoms, rank_two_biased
from spectrum_audit import OUT


def design(s, n):
    s = np.asarray(s, dtype=float)
    if (
        s.shape != (2,)
        or np.any(~np.isfinite(s))
        or not 0 <= s[1] <= s[0]
        or not np.isfinite(n)
        or n < 1
    ):
        raise ValueError(
            "Expected two descending singular values and a bias multiplier of at least one"
        )
    if n == 1 or s[1] == 0:
        return rank_two_biased(s)
    p, q = s
    ratio = q / p

    def angle(x):
        def derivative(theta):
            return (
                np.cos(theta)
                - ratio * np.sin(theta)
                + (n - 1) * ratio * x * np.cos(2 * theta)
            )

        if p == q:
            return np.pi / 4
        return brentq(derivative, np.pi / 4, np.pi / 2, xtol=1e-14)

    def residual(x):
        theta = angle(x)
        c = np.cos(theta)
        h = np.sin(theta)
        return (
            x * (ratio * c + h)
            + (n - 1) * ratio * x * x * h * c
            + 0.5 * n * ratio * x * x
            - 1
        )

    x = brentq(residual, 0.0, 1.0, xtol=1e-14)
    delta = q * x
    theta = angle(x)
    c = np.cos(theta)
    h = np.sin(theta)
    u = delta * np.array([c, h])
    t = n * delta**2
    # Recover the smaller mean from the binding pair constraint, avoiding q-u[1] cancellation.
    m2 = (u[0] * (q + (n - 1) * u[1]) + t / 2) / p
    active = 1 / (1 + (np.sqrt(t) * c / m2) ** 2)
    masses = np.array([[p - u[0] + m2 * h / c, 0.0], [t / (2 * m2), m2 / active]])
    return delta**2, (np.array([1 - active, active]), masses)


def conic(s, n):
    import cvxpy as cp

    p, mean, second, absolute = 0, 0, 0, 0
    cons = []
    for sign in product((-1.0, 1.0), repeat=2):
        g = np.diag(sign)
        h = cp.Variable((3, 3), symmetric=True)
        cons.extend([h >> 0, h >= 0])
        p += h[0, 0]
        mean += g @ h[1:, 0]
        second += g @ h[1:, 1:] @ g
        absolute += h[1:, 1:]
    t = cp.Variable()
    centered = second - cp.outer(s, mean) - cp.outer(mean, s) + np.outer(s, s)
    bias = cp.reshape(mean - s, (2, 1), order="C") * np.sqrt(n - 1)
    cons.extend(
        [
            p == 1,
            cp.bmat([[t * np.eye(2) - centered, bias], [bias.T, np.ones((1, 1))]]) >> 0,
            absolute[0, 1] + second[0, 1] <= t,
            absolute[0, 1] - second[0, 1] <= t,
        ]
    )
    prob = cp.Problem(cp.Minimize(t), cons)
    prob.solve(solver="CLARABEL", tol_gap_abs=1e-9, tol_feas=1e-10, tol_gap_rel=1e-9)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise ValueError(prob.status)
    return float(t.value), prob.status


def main():
    rows = []
    for q in [0.025, 0.1, 0.3, 0.6, 1.0]:
        s = np.array([1.0, q])
        for n in [1, 2, 4, 16, 64, 256]:
            risk, law = design(s, n)
            prob, atoms = finite_atoms(*law)
            e = (atoms - np.diag(s)).reshape(len(prob), -1)
            bias = prob @ e
            block = (e.T @ (prob[:, None] * e) + (n - 1) * np.outer(bias, bias)) / n
            target = np.eye(4)
            target[1:3, 1:3] = 0.5
            np.testing.assert_allclose(block, risk * target, atol=2e-13)
            val, status = conic(s, n)
            np.testing.assert_allclose(val, n * risk, rtol=0, atol=3e-6)
            if q == 1:
                np.testing.assert_allclose(risk, 1 / (np.sqrt(n) + 1 / np.sqrt(2)) ** 2)
            rows.append(
                dict(
                    q=q,
                    n=n,
                    risk=risk,
                    scaled_risk=n * risk,
                    conic=val,
                    status=status,
                    price=q / (n * risk),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "panel_minimax.csv", index=False)
    print(
        "30 moment programs: largest scaled discrepancy",
        np.max(abs(out.scaled_risk - out.conic)),
    )
    print(out.pivot(index="q", columns="n", values="price").round(3))


if __name__ == "__main__":
    main()
