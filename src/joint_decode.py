"""Exactly unbiased joint decoding with one fixed native channel per readout group."""

from itertools import product

import numpy as np


PAIR = tuple(product(range(3), repeat=2))
MASKS = np.array([[a, a+3, a+6, 9+b, 12+b, 15+b] for a, b in PAIR])
REGULARIZATION = .05


def native_probabilities(contrast, second_moment):
    """Keep the hard mask law fixed across all randomized decoders."""
    weights = []
    for offset in (0, 9):
        variance = []
        for i in range(3):
            ids = offset + i + np.arange(3)*3
            d = contrast[:, ids]
            variance.append(np.einsum("ni,ij,nj->n", d, second_moment[np.ix_(ids, ids)], d))
        rms = np.sqrt(np.maximum(0, np.column_stack(variance)))
        width = rms.sum(axis=1, keepdims=True)
        weights.append(.99*np.divide(rms, width, where=width > 0, out=np.full_like(rms, 1/3)) + .01/3)
    return (weights[0][:, :, None] * weights[1][:, None, :]).reshape(-1, 9)


def fit_fixed_decoder(contrast, probabilities, covariance, masks=MASKS):
    """Perform one batched normal-equation solve for the fixed probability law."""
    shape = covariance.shape
    pieces = np.zeros((len(masks), *shape))
    for j, mask in enumerate(masks):
        coords = np.ix_(mask, mask)
        pieces[j][coords] = np.linalg.solve(covariance[coords], np.eye(len(mask)))
    operator = (probabilities @ pieces.reshape(len(masks), -1)).reshape(-1, *shape)
    potential = np.linalg.solve(operator, contrast[:, :, None])[:, :, 0]
    return np.stack([potential[:, mask] @ pieces[j][np.ix_(mask, mask)] for j, mask in enumerate(masks)], axis=1)


def inverse_probability_weights(contrast, probabilities, masks=MASKS):
    covered = np.zeros((len(masks), contrast.shape[1]))
    for j, mask in enumerate(masks):
        covered[j, mask] = 1
    inclusion = probabilities @ covered
    return np.stack([contrast[:, mask]/inclusion[:, mask] for mask in masks], axis=1)


def evaluate_audit(contrast, covariance, audit_residual):
    probs = native_probabilities(contrast, covariance)
    strength = REGULARIZATION * np.trace(covariance)/len(covariance)
    guarded = covariance + strength*np.eye(len(covariance))
    fitted = fit_fixed_decoder(contrast, probs, guarded)
    baseline = inverse_probability_weights(contrast, probs)
    measurements = audit_residual[:, MASKS]
    prediction = np.einsum("nmj,nmj->nm", fitted, measurements)
    inverse = np.einsum("nmj,nmj->nm", baseline, measurements)
    full = np.einsum("ni,ni->n", contrast, audit_residual)
    highest_identity_error = float(np.max(np.abs(np.sum(probs*prediction, axis=1) - full)))
    np.testing.assert_allclose(np.sum(probs * prediction, axis=1), full, rtol=1e-11, atol=1e-11)
    packed = np.zeros((len(contrast), 9, 18))
    inverse_packed = np.zeros_like(packed)
    for j, idx in enumerate(MASKS):
        packed[:, j, idx] = fitted[:, j]
        inverse_packed[:, j, idx] = baseline[:, j]
    np.testing.assert_allclose(np.einsum("ni,nij->nj", probs, packed), contrast, rtol=1e-11, atol=1e-11)
    displacement = fitted - baseline
    trace_price = np.einsum("nm,nmi,nmi->n", probs, displacement, displacement)
    change = (packed - contrast[:, None])
    prior = (inverse_packed - contrast[:, None])
    joint_covariance = np.einsum("nm,nmi,nmj->nij", probs, change, change)
    baseline_covariance = np.einsum("nm,nmi,nmj->nij", probs, prior, prior)
    largest = np.linalg.eigvalsh(joint_covariance)[:, -1]
    reference = np.linalg.eigvalsh(baseline_covariance)[:, -1]
    proof = joint_covariance - baseline_covariance
    np.testing.assert_allclose(np.trace(proof, axis1=1, axis2=2), trace_price, rtol=1e-10, atol=1e-10)
    modeled_gain = -np.einsum("nij,ij->n", proof, covariance)
    assert modeled_gain.min() > -1e-10
    return probs, prediction, inverse, trace_price, largest, reference, modeled_gain, highest_identity_error


def conditional_updates(covariance, contrast, observed):
    """Shared dense prior applied to the same masks, permitting biased estimates."""
    ridge = 1e-6*np.trace(covariance[:18, :18])/18
    corrections, utilities = [], []
    for mask in MASKS:
        local = covariance[np.ix_(mask, mask)] + ridge*np.eye(len(mask))
        raw = contrast @ covariance[:, mask]
        beta = np.linalg.solve(local, raw.T).T
        corrections.append(np.sum(beta*observed[:, mask], axis=1))
        utilities.append(np.sum(beta*raw, axis=1))
    update = np.column_stack(corrections)
    best = np.argmax(utilities, axis=0)
    return update, update[np.arange(len(observed)), best]
