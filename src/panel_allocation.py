"""Check the unequal-contrast reduction against joint worst-case residual optimization."""

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.linalg import block_diag
from scipy.optimize import minimize_scalar

from channel_spectrum import finite_atoms
from panel_minimax import conic, design
from wake_stats import OUT


def moments(s, multiplier):
    risk, law = design(s, multiplier)
    prob, atoms = finite_atoms(*law)
    errors = (atoms - np.diag(s)).reshape(len(prob), -1)
    bias = prob @ errors
    centered = errors - bias
    return centered.T @ (prob[:, None] * centered), bias, risk


def check():
    rows = []
    for first, second in [
        ([1, 0.1], [1, 0.6]),
        ([1, 0.5], [0.5, 0.5]),
        ([2, 0.3], [0.7, 0.02]),
    ]:
        s1, s2 = map(np.asarray, (first, second))
        for weight in [0.15, 0.42, 0.75]:
            moments1 = moments(s1, 1 / weight)
            moments2 = moments(s2, 1 / (1 - weight))
            for spec, alpha, (_, _, risk) in zip(
                [s1, s2], [weight, 1 - weight], [moments1, moments2]
            ):
                val, _ = conic(spec, 1 / alpha)
                np.testing.assert_allclose(val, risk / alpha, atol=3e-7, rtol=0)
            c1, b1, _ = moments1
            c2, b2, _ = moments2

            def envelope(a):
                first = np.linalg.eigvalsh(c1 + np.outer(b1, b1) / a)[-1]
                second = np.linalg.eigvalsh(c2 + np.outer(b2, b2) / (1 - a))[-1]
                return first + second

            envelope_min = minimize_scalar(
                envelope,
                bounds=(1e-12, 1 - 1e-12),
                method="bounded",
                options={"xatol": 1e-14},
            ).fun
            b = np.r_[b1, b2]
            joint = block_diag(c1, c2) + np.outer(b, b)
            h = cp.Variable((len(b), len(b)), symmetric=True)
            task = cp.Problem(
                cp.Maximize(cp.trace(joint @ h)),
                [h >> 0, cp.trace(h[:4, :4]) <= 1, cp.trace(h[4:, 4:]) <= 1],
            )
            task.solve(
                solver="CLARABEL", tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9
            )
            if task.status not in ("optimal", "optimal_inaccurate"):
                raise ValueError(task.status)
            np.testing.assert_allclose(task.value, envelope_min, atol=3e-7, rtol=0)
            rows.append(
                dict(
                    p1=s1[0],
                    q1=s1[1],
                    p2=s2[0],
                    q2=s2[1],
                    design_weight=weight,
                    joint_sdp=task.value,
                    scalar_envelope=envelope_min,
                    status=task.status,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "panel_allocation.csv", index=False)
    print(
        "Largest joint residual optimization discrepancy:",
        abs(df.joint_sdp - df.scalar_envelope).max(),
    )


if __name__ == "__main__":
    check()
