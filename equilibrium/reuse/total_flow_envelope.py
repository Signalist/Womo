"""Exact two-port pressure-trial energy extrema under an interval of total flow."""

from itertools import combinations

import numpy as np

from saigup_meter_error import PairEnvelope


NORMALS = np.repeat([[1, 0], [0, 1], [1, 1]], 4, axis=0) * np.tile([-1, -1, 1, 1], 3)[:, None]
SLOPES = np.tile([0, -1, 0, 1], 3)
GUARD = 2e-12


def affine_candidates():
    """Origin, closest point on each line, and each intersection of two lines."""
    transforms = [np.zeros((2, len(NORMALS)))]
    for i, normal in enumerate(NORMALS):
        transform = np.zeros_like(transforms[0])
        transform[:, i] = normal / (normal @ normal)
        transforms.append(transform)
    for i, j in combinations(range(len(NORMALS)), 2):
        lines = NORMALS[[i, j]]
        if abs(np.linalg.det(lines)) > 0.5:
            transform = np.zeros_like(transforms[0])
            transform[:, [i, j]] = np.linalg.inv(lines)
            transforms.append(transform)
    return np.array(transforms)


TRANSFORMS = affine_candidates()
VELOCITIES = TRANSFORMS @ SLOPES
GROWTH = VELOCITIES @ NORMALS.T - SLOPES
SQUARE = (VELOCITIES**2).sum(axis=1)


class TotalFlowEnvelope(PairEnvelope):
    """Project bounded group masses and a bounded total onto targets and total."""

    def ratios(self, lower, upper, total_lower, total_upper):
        lo = np.maximum(np.atleast_2d(lower), 0)
        hi = np.minimum(np.atleast_2d(upper), total_upper)
        assert lo.shape == hi.shape and np.all(lo <= hi) and 0 < total_lower <= total_upper
        if self.has_rest:
            lo = np.column_stack((lo, np.zeros(len(lo))))
            hi = np.column_stack((hi, np.full(len(hi), total_upper)))
        total_lo = np.maximum(total_lower, lo.sum(axis=1))
        total_hi = np.minimum(total_upper, hi.sum(axis=1))
        assert np.all(total_lo <= total_hi + GUARD)
        constants = np.stack((
            -lo @ self.forced, hi @ (1 - self.forced), hi @ self.touched, -lo @ (1 - self.touched),
        ), axis=-1).reshape(len(lo), -1, len(NORMALS))
        energies = ratio_extrema(constants, total_lo, total_hi)
        return energies


def ratio_extrema(constants, total_lo, total_hi):
    # Each row is one physical target in one state. The candidates are affine in Q.
    target_count = constants.shape[1]
    rhs = constants.reshape(-1, len(NORMALS))
    origins = np.einsum("nq,piq->npi", rhs, TRANSFORMS)
    slack = rhs[:, None, :] - origins @ NORMALS.T + GUARD
    roots = slack / np.where(GROWTH == 0, 1, GROWTH)
    lo = np.maximum(np.repeat(total_lo, target_count)[:, None],
                    np.max(np.where(GROWTH < 0, roots, -np.inf), axis=-1))
    hi = np.minimum(np.repeat(total_hi, target_count)[:, None],
                    np.min(np.where(GROWTH > 0, roots, np.inf), axis=-1))
    feasible = (lo <= hi + GUARD) & ~np.any((GROWTH == 0) & (slack < 0), axis=-1)
    assert np.all(np.any(feasible, axis=1))
    lo = np.where(feasible, lo, 1)
    hi = np.where(feasible, np.maximum(lo, hi), 1)

    # ||a + b Q||²/Q is convex in positive Q, with at most one stationary point.
    offset = np.sum(origins**2, axis=-1)
    stationary = np.sqrt(offset / np.where(SQUARE > 0, SQUARE, 1))
    at_min = np.where(SQUARE > 0, np.clip(stationary, lo, hi), hi)

    def objective(q):
        return np.sum((origins + VELOCITIES * q[..., None])**2, axis=-1) / q

    low = np.min(np.where(feasible, objective(at_min), np.inf), axis=1)
    high = np.max(np.where(feasible, np.maximum(objective(lo), objective(hi)), -np.inf), axis=1)
    return low.reshape(constants.shape[:2]), high.reshape(constants.shape[:2])


def pressure_verdict(energy, nominal, resistance, cap):
    low, high = energy
    lower = nominal / (1 - resistance * low / (2 * nominal))
    upper = nominal + resistance * high
    guard = 2e-9 * nominal
    return np.where(upper < cap - guard, 1, np.where(lower > cap + guard, -1, 0))
