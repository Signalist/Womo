"""Recompute shared forecast scores from raw NDBC files and a primal decoder."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_decode_replay import parse_weather
from native_menu_weather import FIT, TABLE, members
from ndbc_deployment import ROOT
from spectral_guard_check import bisect


BASIS = np.column_stack(([1., -1., 0.], [1., 1., -2.])) / np.sqrt([2., 6.])
AXES = np.arange(18).reshape(2, 3, 3).transpose(0, 2, 1)
MASKS = np.array([np.r_[a, b] for a in AXES[0] for b in AXES[1]])
OUTPUT = Path("results/icml/native_menu_replay.json")


def predict(features, persistence, model):
    standardized = (features - model["feature_mean"]) / model["feature_std"]
    return persistence + standardized @ np.asarray(model["slope"]) + model["intercept"]


def response_geometry(metric):
    # A unit basis in whitened readout coordinates, lifted to the full signal.
    count, width = MASKS.shape
    response = np.zeros((count * width * 2, 18, count, 2))
    incidence = np.zeros((18, count))
    for j, mask in enumerate(MASKS):
        inverse = np.linalg.inv(np.linalg.cholesky(metric[np.ix_(mask, mask)]).T)
        for output in range(2):
            start = (2 * j + output) * width
            response[start:start + width, :, j, output][:, mask] = inverse.T
        incidence[mask, j] = 1
    return response, incidence


def decode(d, covariance, response, incidence):
    marginal = []
    for group in AXES:
        rms = np.sqrt([np.trace(d[ids].T @ covariance[np.ix_(ids, ids)] @ d[ids])
                       for ids in group])
        if rms.sum() == 0:
            marginal.append(np.full(3, 1 / 3))
        else:
            marginal.append(.99 * rms / rms.sum() + .01 / 3)
    p = np.outer(*marginal).ravel()
    roots = np.sqrt(p)
    mean = np.einsum("vdjo,j->vdo", response, roots)
    weights = np.zeros((18, len(p), 2))
    for j, ids in enumerate(MASKS):
        weights[ids, j, :] = d[ids] / (incidence @ p)[ids, None]
    base = ((weights - d[:, None, :]) * roots[None, :, None]).reshape(18, -1)

    h = base @ base.T
    values, vectors = zip(*(np.linalg.eigh(h[g, g]) for g in (slice(0, 9), slice(9, 18))))
    values = np.concatenate(values)
    vectors = np.block([[vectors[0], np.zeros((9, 9))], [np.zeros((9, 9)), vectors[1]]])
    top = values.max()
    if top == 0:
        return p, base, base, 1.
    active = top - values <= 1e-10 * top
    v, complement = vectors[:, active], vectors[:, ~active]

    count = len(response)
    linear = response.reshape(count, 18, -1)
    unbiased = mean.reshape(count, -1).T
    local = (v.T @ linear).reshape(count, -1).T
    cross = (linear @ (base.T @ v) / np.sqrt(top)).reshape(count, -1).T
    constraints = np.vstack((unbiased, local, cross))
    lengths = np.linalg.norm(constraints, axis=1)
    keep = lengths > 1e-13 * lengths.max()
    _, singular, right = np.linalg.svd(constraints[keep] / lengths[keep, None], full_matrices=True)
    space = right[np.count_nonzero(singular > 1e-11 * singular[0]):].T
    # The unconstrained solution is the minimum-norm solution of the primal
    # linear unbiasedness equations. Its change projects onto the nullspace.
    unbounded = np.linalg.lstsq(unbiased, d.ravel(), rcond=None)[0]
    weighted_base = (weights * roots[None, :, None]).reshape(-1)
    whitened_base = np.linalg.lstsq(linear.reshape(count, -1).T, weighted_base, rcond=None)[0]
    direction = np.einsum("v,vij->ij", space @ (space.T @ (unbounded - whitened_base)), linear)
    guarded = base + bisect(base, top, complement, direction) * direction
    return p, base, guarded, np.linalg.norm(guarded, ord=2)**2 / top


def verify_site(row, station, year, old, lock):
    path = ROOT / f"{station}h{year}.txt.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256
    features, persistence, observed, _ = parse_weather(path, year)
    naive = persistence[:, :18]
    full = predict(features, persistence, old["model"])[:, :18]
    reduced = predict(features[:, [0, 1, 2, 9, 10, 11, 12]], persistence, lock["reduced_model"])[:, :18]
    forecasts = np.stack((naive, reduced, full), axis=-1)
    anchor = full + np.asarray(old["moments"]["center"])[:18]
    truth = observed[:, :18]
    losses = np.mean((truth[:, :, None] - forecasts)**2, axis=1)
    covariance = np.asarray(old["moments"]["covariance"])[:18, :18]
    metric = covariance + .05 * np.trace(covariance) / 18 * np.eye(18)
    response, incidence = response_geometry(metric)
    statistics, bounds, biases = [], [], []
    for f, residual, dense in zip(forecasts, truth - anchor, losses):
        d = -f @ BASIS / 9
        p, base, guarded, bound = decode(d, covariance, response, incidence)
        errors = np.stack((base.T @ residual, guarded.T @ residual)).reshape(2, -1, 2)
        scores = dense @ BASIS + errors / np.sqrt(p)[None, :, None]
        chosen = np.argmin(scores @ BASIS.T, axis=-1)
        regret = (dense[chosen] - dense.min()) @ p
        mse = (errors**2).sum(axis=(1, 2))
        statistics.append(np.r_[mse, regret])
        bounds.append(bound)
        biases.append(np.max(np.abs((scores - dense @ BASIS).transpose(0, 2, 1) @ p)))
    summary = np.mean(statistics, axis=0)
    frozen = np.array([row.sse_ip, row.sse_guard, row.regret_ip, row.regret_guard])
    np.testing.assert_allclose(summary, frozen, rtol=1e-9, atol=1e-12)
    assert len(statistics) == row.windows and max(bounds) <= 1 + 5e-10 and max(biases) < 1e-11
    return {"site": row.site, "windows": len(statistics),
            "maximum_mse_discrepancy": float(np.max(np.abs(summary[:2] - frozen[:2]))),
            "maximum_regret_discrepancy": float(np.max(np.abs(summary[2:] - frozen[2:]))),
            "maximum_bias": float(max(biases)), "maximum_variance_ratio": float(max(bounds))}


def exact_controls():
    wedge = np.array([[1., 0.], [-.5, np.sqrt(3)/2], [-.5, -np.sqrt(3)/2]])
    left = 3 * np.eye(3) - wedge @ wedge.T
    np.testing.assert_allclose(np.linalg.eigvalsh(left), [1.5, 1.5, 3.])
    assert np.max(np.abs(left @ np.ones(3) - 3)) < 1e-12
    basis = np.array([[1., 0.], [0., 1.], [-1., -1.]])
    # Four free perturbations of a 3x3 joint law with zero marginal changes.
    perturbations = [np.outer(a, b) for a in basis.T for b in basis.T]
    pair = wedge[:, 0]
    pair_eigenvalues, pair_modes = np.linalg.eigh(3 * np.diag(pair**2) - np.outer(pair, pair))
    np.testing.assert_allclose(pair_eigenvalues, [0., .75, 2.25], atol=1e-12)
    pair_witness = (3 * pair * pair_modes[:, -1])[:, None]
    joint_witness = np.sqrt(3.) * wedge
    ranks = [np.linalg.matrix_rank(np.column_stack(
        [(change.T @ witness).ravel() for change in perturbations]))
        for witness in (pair_witness, joint_witness)]
    assert ranks == [2, 4]
    ratios = []
    for k in range(2, 13):
        truth = np.ones(k)
        truth[0] = 0.
        error = -(np.eye(k) - 1/k)
        # A tiny gap reduction makes all reported winners strict.
        truth *= 1 - 1e-10
        report = truth + error
        winner = np.argmin(report, axis=1)
        assert np.array_equal(winner, np.arange(k))
        regret = np.mean(truth[winner])
        bound = np.sqrt((1-1/k) * np.sum(error**2)/k)
        ratios.append(float(regret/bound))
    assert min(ratios) > 1 - 2e-10 and max(ratios) <= 1
    return {"scalar_coupling_constraint_rank": int(ranks[0]),
            "two_contrast_coupling_constraint_rank": int(ranks[1]),
            "minimum_regret_sharpness_ratio": min(ratios)}


def main():
    sites = pd.read_csv(TABLE, float_precision="round_trip").set_index("site", drop=False)
    old = json.loads(Path("configs/icml/joint_decode_weather_lock.json").read_text())
    lock = json.loads(FIT.read_text())
    replay = {}
    for region, station, year in members():
        row = sites.loc[f"{station}-{year}"]
        if row.windows and region not in replay:
            replay[region] = verify_site(row, station, year, old, lock)
            if len(replay) == 2:
                break
    assert len(replay) == 2
    payload = json.dumps({"raw_replays": list(replay.values()), "controls": exact_controls()},
                         indent=2, allow_nan=False) + "\n"
    OUTPUT.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
