"""Optimize fixed-marginal native sampling with spectral cuts in four variables."""

import numpy as np
from scipy.optimize import linprog

from native_slack import LAW


PROBABILITY_DIRECTIONS = LAW.reshape(4, 9).T
GROUPS = (slice(0, 9), slice(9, 18))


def transformed_cross(reference, cross, slack):
    values, vectors = np.linalg.eigh(np.stack([reference[group, group] for group in GROUPS]))
    baseline = values[:, -1].max()
    if baseline <= 0:
        return np.zeros_like(cross)
    margins = 1 + slack - values/baseline
    cross = np.einsum("ia,kij,jb->kab", vectors[0], cross/baseline, vectors[1])
    return cross / np.sqrt(margins[0, :, None] * margins[1, None, :])


def optimize(p, reference, cross, moment, slack, tolerance=1e-5, limit=48):
    if slack <= 0:
        raise ValueError("The separation solver requires positive slack.")
    gradient = -2 * np.einsum("kab,ab->k", cross, moment[GROUPS[0], GROUPS[1]])
    scale = np.linalg.norm(gradient)
    if scale == 0:
        return p.copy(), 0., 0., 0
    objective = gradient/scale
    geometry = transformed_cross(reference, cross, slack)
    constraints = -PROBABILITY_DIRECTIONS.copy()
    ceilings = p.copy()
    center = p @ PROBABILITY_DIRECTIONS
    low = PROBABILITY_DIRECTIONS.min(axis=0) - center
    high = PROBABILITY_DIRECTIONS.max(axis=0) - center
    best = np.zeros(4)
    lower, upper = 0., float(np.sum(np.maximum(low*objective, high*objective)))
    for iteration in range(1, limit+1):
        proposal = linprog(-objective, A_ub=constraints, b_ub=ceilings,
                           bounds=(None, None), method="highs",
                           options={"dual_feasibility_tolerance": 1e-9,
                                    "primal_feasibility_tolerance": 1e-9})
        if not proposal.success:
            raise RuntimeError(proposal.message)
        theta = proposal.x
        multipliers = np.maximum(0., -proposal.ineqlin.marginals)
        dual_residual = objective - constraints.T @ multipliers
        dual_value = ceilings @ multipliers + np.maximum(low*dual_residual, high*dual_residual).sum()
        upper = min(upper, dual_value + 2e-12)

        left, singular, right = np.linalg.svd(np.einsum("k,kij->ij", theta, geometry),
                                              full_matrices=False)
        delta = PROBABILITY_DIRECTIONS @ theta
        probability_scale = np.max(-delta/p)
        contraction = max(1., singular[0], probability_scale)
        interior = theta / (contraction * (1+2e-12))
        value = objective @ interior
        if value > lower:
            lower, best = value, interior
        if upper - lower <= tolerance*max(lower, 1e-6):
            break

        cut = np.einsum("i,kij,j->k", left[:, 0], geometry, right[0])
        constraints = np.vstack((constraints, cut))
        ceilings = np.r_[ceilings, 1.]
    if upper + 1e-10 < lower:
        raise ArithmeticError("The spectral upper bound fell below a feasible value.")
    return p + PROBABILITY_DIRECTIONS @ best, lower*scale, max(upper, lower)*scale, iteration
