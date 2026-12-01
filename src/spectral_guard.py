"""Unbiased joint decoding at the exact inverse-probability worst-direction variance."""

import numpy as np

from joint_decode import MASKS, REGULARIZATION, fit_fixed_decoder, inverse_probability_weights, native_probabilities


def error_matrix(weights, contrast, probabilities, masks=MASKS):
    values = np.tile(-contrast[:, None, :], (1, len(masks), 1))
    for j, indices in enumerate(masks):
        values[:, j, indices] += weights[:, j]
    return (values * np.sqrt(probabilities[:, :, None])).transpose(0, 2, 1)


def projection(masks, sqrt_probability, inverse_cholesky, base, saturated, worst_variance, direction):
    """Project a whitened decoder direction onto the linear constraints on the minimizing set."""
    count, width = masks.shape
    dimension = len(base)
    columns = count * width
    mean = np.zeros((dimension, columns))
    local = np.zeros((saturated.shape[1] * count, columns))
    cross = np.zeros((saturated.shape[1], dimension, columns))
    top_scores = saturated.T @ base / np.sqrt(worst_variance)
    for j, coordinates in enumerate(masks):
        columns_j = slice(j*width,(j+1)*width)
        inv = inverse_cholesky[j]
        mean[coordinates, columns_j] = sqrt_probability[j] * inv
        local[j*saturated.shape[1]:(j+1)*saturated.shape[1], columns_j] = saturated[coordinates].T @ inv
        cross[:, coordinates, columns_j] = top_scores[:, j, None, None] * inv[None]
    constraints = np.vstack([mean, local, cross.reshape(-1, columns)])
    norms = np.linalg.norm(constraints, axis=1)
    keep = norms > 1e-13*np.max(norms)
    constraints = constraints[keep]/norms[keep, None]
    _, values, row_vectors = np.linalg.svd(constraints, full_matrices=False)
    basis = row_vectors[values > 1e-11*values[0]]
    return direction - basis.T@(basis@direction)


def spectral_step(covariance_eigenvalues, eigenvectors, base, change, index):
    """Return the exact largest permitted step (capped at one for this metric optimum)."""
    slack = covariance_eigenvalues[-1] - covariance_eigenvalues[index]
    if not len(slack):
        return 1.
    transform = eigenvectors[:, index].T / np.sqrt(slack)[:, None]
    x = transform @ base
    y = transform @ change
    cross = x @ y.T + y @ x.T
    pencil = np.block([[cross, y], [y.T, np.zeros((y.shape[1], y.shape[1]))]])
    top = np.linalg.eigvalsh(pencil)[-1]
    return 1. if top <= 1. else (1-1e-12)/top


def solve(contrast, probabilities, covariance, masks=MASKS):
    """Return the baseline, unconstrained, and variance-capped unbiased decoders."""
    baseline = inverse_probability_weights(contrast, probabilities, masks)
    covariance = covariance + REGULARIZATION*np.trace(covariance)/len(covariance)*np.eye(len(covariance))
    joint = fit_fixed_decoder(contrast, probabilities, covariance, masks)
    factors = np.stack([np.linalg.cholesky(covariance[np.ix_(i, i)]).T for i in masks])
    inverses = np.linalg.solve(factors, np.broadcast_to(np.eye(len(masks[0])), factors.shape))
    raw_error = error_matrix(baseline, contrast, probabilities, masks)
    values, vectors = np.linalg.eigh(raw_error @ raw_error.transpose(0, 2, 1))
    change = joint - baseline
    W = np.sqrt(probabilities)
    algebraic = (np.einsum("kij,nkj->nki", factors, change)*W[:,:,None]).reshape(len(W), -1)
    capped = baseline.copy()
    scale = np.zeros(len(W))
    projected_fraction = np.zeros(len(W))
    for n in range(len(contrast)):
        worst = values[n,-1]
        if worst <= 0:
            continue
        protected = (worst-values[n]) <= 1e-10*worst
        change_w = projection(masks, W[n], inverses, raw_error[n], vectors[n][:,protected], worst, algebraic[n])
        raw = np.einsum("mai,mi->ma", inverses, change_w.reshape(masks.shape))/W[n,:,None]
        full = np.zeros_like(raw_error[n])
        for j, mask in enumerate(masks):
            full[mask, j] = W[n,j] * raw[j]
        scale[n] = spectral_step(values[n], vectors[n], raw_error[n], full, ~protected)
        capped[n] += scale[n]*raw
        flattened = np.linalg.norm(algebraic[n])
        if flattened > 0:
            projected_fraction[n] = np.linalg.norm(change_w)**2 / flattened**2
    err = error_matrix(capped, contrast, probabilities, masks)
    worst_capped = np.linalg.eigvalsh(err@err.transpose(0,2,1))[:,-1]
    np.testing.assert_allclose(err @ W[:,:,None], 0., rtol=1e-11, atol=1e-11)
    if not np.all(worst_capped <= (1.+5e-10)*values[:,-1]+1e-23):
        raise ValueError("The guarded decoder violated the minimax baseline")
    return baseline, joint, capped, scale, projected_fraction


def lottery(contrast, covariance, residual):
    probabilities = native_probabilities(contrast, covariance)
    baseline, joint, guard, step, retained = solve(contrast, probabilities, covariance)
    read = residual[:, MASKS]
    readouts = [np.einsum("nmi,nmi->nm", w, read) for w in (baseline, joint, guard)]
    return probabilities, readouts, step, retained
