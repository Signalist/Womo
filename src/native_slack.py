"""A certified ray for coupling native choices at minimum white-noise sensitivity."""

import numpy as np

from native_menu import error_matrix
from native_menu_weather import BASIS, MASKS
from joint_decode import inverse_probability_weights


AXES = np.arange(9).reshape(3, 3).T
LAW = np.einsum("ia,jb->abij", BASIS, BASIS).reshape(4, 3, 3)
SLACK = np.array([.0001, .001, .01, .05])


def geometry(contrast, p):
    weights = np.stack([inverse_probability_weights(contrast[:, :, k], p)
                        for k in range(contrast.shape[-1])], axis=-1)
    errors = error_matrix(weights, contrast, p)
    reference = errors @ errors.transpose(0, 2, 1)
    marginals = p.reshape(-1, 3, 3)
    full = []
    for offset, mass in ((0, marginals.sum(axis=2)), (9, marginals.sum(axis=1))):
        blocks = np.zeros((len(p), 3, 9, contrast.shape[-1]))
        for j, ids in enumerate(AXES):
            blocks[:, j, ids, :] = contrast[:, offset+ids, :] / mass[:, j, None, None]
        full.append(blocks)
    cross = np.einsum("kij,niax,njbx->nkab", LAW, *full)
    return weights, reference, cross


def ray(p, reference, cross, moment, slacks=SLACK):
    sides = (slice(0, 9), slice(9, 18))
    eig, vec = np.linalg.eigh(np.stack([reference[s, s] for s in sides]))
    leading = int(np.argmax(eig[:, -1]))
    trailing = 1-leading
    t = eig[leading, -1]
    flat = np.broadcast_to(p, (len(slacks), len(p))).copy()
    zero = np.zeros(len(slacks))
    if t <= 0:
        return flat, zero, zero, False

    gradient = -2*np.einsum("kab,ab->k", cross, moment[sides[0], sides[1]])
    if leading == 1:
        cross = cross.transpose(0, 2, 1)
    cross = np.einsum("ia,kij,jb->kab", vec[leading], cross/t, vec[trailing])
    gap_a = 1-eig[leading, :-1]/t
    gap_b = 1-eig[trailing]/t
    if min(gap_a.min(), gap_b.min()) <= 1e-10:
        return flat, zero, zero, False

    witness = cross[:, -1, :].T
    normalized = witness / np.sqrt(gap_b[:, None])
    _, s, right = np.linalg.svd(normalized, full_matrices=False)
    if s[-1] <= 1e-10*s[0]:
        return flat, zero, zero, False
    slope = np.linalg.norm((right @ gradient)/s)
    if slope == 0:
        return flat, zero, zero, True
    direction = right.T @ ((right @ gradient)/s**2) / slope
    dprob = np.einsum("k,kij->ij", direction, LAW).ravel()
    possible = dprob < 0
    positive_step = np.min(-p[possible]/dprob[possible])
    mixed = np.einsum("k,kab->ab", direction, cross[:, :-1, :])
    curvature = np.linalg.norm(mixed/np.sqrt(gap_a[:, None]*gap_b[None, :]), ord=2)**2
    alpha = np.minimum(np.sqrt(slacks/(1+slacks*curvature)), positive_step*(1-1e-12))
    probabilities = p[None, :] + alpha[:, None]*dprob
    upper = []
    for slack in slacks:
        _, values, vectors = np.linalg.svd(witness/np.sqrt(gap_b[:, None]+slack),
                                           full_matrices=False)
        upper.append(np.sqrt(slack)*np.linalg.norm((vectors @ gradient)/values))
    return probabilities, alpha*slope, np.asarray(upper), True


def assess_design(contrast, p, moment):
    weights, reference, cross = geometry(contrast, p)
    cases = [ray(draw, matrix, basis, moment) for draw, matrix, basis in zip(p, reference, cross)]
    changed, pilot_gain, upper, valid = map(np.asarray, zip(*cases))
    baseline = np.linalg.eigvalsh(reference)[:, -1]
    observed_cap = np.stack([
        np.linalg.norm(error_matrix(weights, contrast, draw), ord=2, axis=(1, 2))**2
        for draw in changed.transpose(1, 0, 2)
    ], axis=1)
    ratios = np.divide(observed_cap, baseline[:, None], where=baseline[:, None]>0,
                       out=np.ones_like(observed_cap))
    np.testing.assert_array_less(ratios, np.broadcast_to(1 + SLACK + 5e-10, ratios.shape))
    if np.min(changed) < -1e-14:
        raise ValueError("A coupling has negative probability.")
    for axis in (2, 3):
        target = p.reshape(-1, 3, 3).sum(axis=axis-1)
        actual = changed.reshape(len(p), len(SLACK), 3, 3).sum(axis=axis)
        np.testing.assert_allclose(actual, np.broadcast_to(target[:, None], actual.shape), atol=1e-12)
    noise_atom = np.sum(weights**2, axis=(2, 3))
    base_noise = np.sum(noise_atom*p, axis=1)
    noise = np.sum(noise_atom[:, None]*changed, axis=2)
    np.testing.assert_allclose(noise, np.broadcast_to(base_noise[:, None], noise.shape), atol=1e-12)
    np.testing.assert_array_less(pilot_gain, upper+1e-12)
    return weights, changed, pilot_gain, upper, valid, ratios, noise-base_noise[:, None]
