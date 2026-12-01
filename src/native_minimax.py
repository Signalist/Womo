"""Minimax native readouts with structurally block-supported eigenvectors."""

from itertools import combinations

import numpy as np

from joint_decode import MASKS, REGULARIZATION, fit_fixed_decoder, inverse_probability_weights
from spectral_guard import error_matrix, projection, spectral_step


def block_spectrum(errors):
    """Diagonalize each independent native group separately to retain its exact support."""
    groups = (slice(0, 9), slice(9, 18))
    basis = np.zeros((len(errors), 18, 18))
    spectra = []
    for group in groups:
        local = errors[:, group]
        eigenvalues, vectors = np.linalg.eigh(local @ local.transpose(0, 2, 1))
        spectra.append(eigenvalues)
        basis[:, group, group] = vectors
    values = np.column_stack(spectra)
    order = np.argsort(values, axis=1)
    return np.take_along_axis(values, order, axis=1), np.take_along_axis(basis, order[:, None], axis=2)


def guarded_weights(contrast, probabilities, covariance):
    """Version of the guarded decoder for the independent two-by-three native mask law."""
    baseline = inverse_probability_weights(contrast, probabilities)
    metric = covariance + REGULARIZATION*np.trace(covariance)/len(covariance)*np.eye(len(covariance))
    correction = fit_fixed_decoder(contrast, probabilities, metric)-baseline
    factors = np.stack([np.linalg.cholesky(metric[np.ix_(i, i)]).T for i in MASKS])
    inverse = np.linalg.solve(factors, np.broadcast_to(np.eye(MASKS.shape[1]), factors.shape))
    root = np.sqrt(probabilities)
    whitened = np.einsum("kij,nkj,nk->nki", factors, correction, root).reshape(len(root), -1)
    errors = error_matrix(baseline, contrast, probabilities)
    eigenvalues, vectors = block_spectrum(errors)
    guarded = baseline.copy()
    for i, (values, axes, base) in enumerate(zip(eigenvalues, vectors, errors)):
        worst = values[-1]
        if worst <= 0:
            continue
        protected = (worst-values) <= 1e-10*worst
        projected = projection(MASKS, root[i], inverse, base, axes[:, protected], worst, whitened[i])
        moved = np.einsum("mai,mi->ma", inverse, projected.reshape(MASKS.shape))
        full = np.zeros_like(base)
        for j, mask in enumerate(MASKS):
            full[mask, j] = moved[j]
        step = spectral_step(values, axes, base, full, ~protected)
        guarded[i] += step*moved/root[i, :, None]
    return guarded


def local_errors(contrast, probabilities):
    # A native axis contributes the same three coordinates every time it is drawn.
    errors = np.tile(-contrast[:, None], (1, 3))
    for i in range(3):
        errors[i::3, i] += contrast[i::3]/probabilities[i]
    return errors


def disk_minimum(cost, operator, independent):
    """Minimize a linear cost on the unit disk intersected by readout nonnegativity."""
    width = cost.size
    c = np.pad(cost, (0, 2-width))
    A = np.pad(operator, ((0, 0), (0, 2-width)))
    norm = np.linalg.norm(c)
    if norm == 0:
        return np.zeros(width)
    polar = -c/norm
    if np.all(independent+A@polar >= 0):
        return polar[:width]

    candidates = [np.zeros(2)]
    lengths = np.linalg.norm(A, axis=1)
    for line, mass, length in zip(A, independent, lengths):
        if length >= mass:
            radial = line/length
            center = -(mass/length)*radial
            side = np.sqrt(max(0., 1-center@center))*np.array([-radial[1], radial[0]])
            candidates.extend((center+side, center-side))
    for i, j in combinations(range(len(independent)), 2):
        idx = [i, j]
        if abs(np.linalg.det(A[idx])) <= 1e-12*lengths[i]*lengths[j]:
            continue
        corner = np.linalg.solve(A[idx], -independent[idx])
        if corner@corner <= 1+1e-12:
            candidates.append(corner)
    points = np.asarray(candidates)
    feasible = points[np.all(independent+points@A.T >= -1e-12, axis=1)]
    point = feasible[np.argmin(feasible@c)][:width]
    delta = operator@point
    negative = delta < 0
    shorten = np.min(independent[negative]/-delta[negative], initial=1.)
    return point*min(shorten, 1/max(1., np.linalg.norm(point)))


def noise_neutral_coupling(contrast, independent, covariance):
    """Optimize the law with both minimum worst residual variance and minimum white noise."""
    p, q = independent.reshape(3, 3).sum(axis=1), independent.reshape(3, 3).sum(axis=0)
    left, right = local_errors(contrast[:9], p), local_errors(contrast[9:], q)
    U, a, Vt = np.linalg.svd(left*np.sqrt(p), full_matrices=False)
    W, b, Zt = np.linalg.svd(right*np.sqrt(q), full_matrices=False)
    cap = max(a[0], b[0])**2
    if cap == 0 or min(a[1]**2, b[1]**2) <= 1e-15*cap:
        return independent.copy()
    kept_left = (cap-a*a > 1e-10*cap) & (a*a > 1e-15*cap)
    kept_right = (cap-b*b > 1e-10*cap) & (b*b > 1e-15*cap)
    if not kept_left.any() or not kept_right.any():
        return independent.copy()
    s = np.sqrt(cap-a[kept_left]**2)
    t = np.sqrt(cap-b[kept_right]**2)
    c = ((U[:, kept_left].T@covariance[:9, 9:]@W[:, kept_right])*s[:, None]*t).ravel()
    P = np.sqrt(p)[:, None]*Vt[kept_left].T*s/a[kept_left]
    Q = np.sqrt(q)[:, None]*Zt[kept_right].T*t/b[kept_right]
    operator = np.einsum("ia,jb->ijab", P, Q).reshape(9, -1)
    delta = operator@disk_minimum(c, operator, independent)
    coupled = independent + delta
    if coupled.min() < 0.:
        negative = delta < 0.
        bound = np.min(independent[negative]/-delta[negative], initial=1.)
        coupled = independent + (1-1e-12)*bound*delta
    if coupled.min() < 0.:
        raise ValueError("The coupled readout produced negative probability")
    return coupled
