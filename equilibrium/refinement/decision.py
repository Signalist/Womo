"""A decision-specific upper bound on the remaining number of exact queries."""
import numpy as np
from qualify import risk


def decision(lo, hi, k, target):
    if risk(hi, k) <= target:
        return True
    if risk(lo, k) > target:
        return False
    return None


def candidates(lo, hi, pending, k, target):
    if decision(lo, hi, k, target) is not None:
        return np.zeros_like(pending)
    leaders = np.argpartition(hi, -k)[-k:]
    floor = np.min(hi[leaders])
    # Largest attainable k-sum among subsets required to contain each j.
    peak = np.sum(hi[leaders]) + np.minimum(hi - floor, 0.)
    buffer = 32 * np.finfo(float).eps * k * max(1., np.max(abs(hi)), abs(target))
    return pending & (hi + buffer >= np.partition(lo, -k)[-k]) & (peak + buffer >= k * target)


def width_plan(lo, hi, k, tolerance):
    """Shortest fixed list making worst-case residual tail-width <= tolerance.

    Return the queried coordinates in decreasing pivot saving. A zero-width
    (exact) observation at a coordinate is assumed in this planning problem.
    """
    target = risk(lo, k) + tolerance
    if risk(hi, k) <= target:
        return np.array([], dtype=int)
    if k == 1:
        ids = np.flatnonzero(hi > target)
        return ids[np.argsort(-hi[ids], kind='stable')]
    pivots = np.unique(np.r_[lo, hi])
    pivots = pivots[pivots <= target]
    high = np.maximum(hi - pivots[:, None], 0.)
    savings = high - np.maximum(lo - pivots[:, None], 0.)
    need = high.sum(axis=1) - k * (target - pivots)
    order = np.argsort(-savings, axis=1, kind='stable')
    achieved = np.cumsum(np.take_along_axis(savings, order, axis=1), axis=1)
    length = 1 + np.sum(achieved < need[:, None], axis=1)
    pivot = np.argmin(length)
    plan = order[pivot, :length[pivot]]
    # Check actual top-k after collapse; rare floating-point degeneracies
    # may conservatively add observations without relaxing the certificate.
    collapsed = hi.copy()
    collapsed[plan] = lo[plan]
    if risk(collapsed, k) > target + 1e-12 * max(1., abs(target)):
        return order[pivot]
    return plan


def implied_scalar_bounds(young, inv, obs):
    reference, lower, upper = obs
    return (lower / np.max(young / reference, axis=1) * (1-1e-12),
            upper * np.max(inv * reference, axis=1) * (1+1e-12))


def conic_value(columns, payoff):
    """Any feasible conic combination certifies its objective (round outward)."""
    from scipy.optimize import linprog
    solved = linprog(-payoff, A_ub=columns, b_ub=np.ones(len(columns)), bounds=(0, None),
                     method='highs')
    if not solved.success:
        raise ArithmeticError(solved.message)
    coef = np.maximum(solved.x, 0.)
    coef /= max(1., np.max(columns @ coef)) * (1 + 1e-11)
    return float(coef @ payoff) * (1 - 1e-12)


def conic_tighten(young, obs, lo, hi, k, target, pending, last):
    """Lazily rescore upper leaders until no leader has stale scalar bounds."""
    sources = np.array([o[0] for o in obs])
    lower = np.array([o[1] for o in obs])
    upper = np.array([o[2] for o in obs])
    count = 0
    while decision(lo, hi, k, target) is None:
        leaders = np.argpartition(hi, -k)[-k:]
        stale = [i for i in leaders if pending[i] and last[i] < len(obs)]
        if not stale:
            break
        for i in stale:
            rel = (sources / young[i]).T
            hi[i] = min(hi[i], 1 / conic_value(rel, 1 / upper))
            lo[i] = max(lo[i], conic_value(1 / rel, lower))
            last[i] = len(obs)
            count += 2
    return count
