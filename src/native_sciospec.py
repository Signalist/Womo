"""Replay the frozen ScioSpec forecast audit and equal-precision cost."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import helmert

from joint_decode import MASKS
from native_exchange import optimize
from native_product import energies, mean_geometry, product
from native_menu import error_matrix
from native_sciospec_source import LOCK, ROOT, STEADY_LOCK, csv_path, validate

OUT = Path("results/icml")
BASIS = helmert(3).T
ELECTRODES = ("el_5", "el_9", "el_13")
SLACK = .01


def read_member(member, root=ROOT, ground=2, allow_empty=False):
    path = csv_path(member, root)
    payload = path.read_bytes()
    validate(payload, member)
    groups = defaultdict(dict)
    samples = set()
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"phi", "datetime", "n_sample", "inj_el_vcc", "inj_el_gnd", *ELECTRODES}
        if not required.issubset(rows.fieldnames):
            raise ValueError(f"Unexpected CSV schema in {path.name}.")
        for row in rows:
            if int(row["inj_el_vcc"]) != 1:
                continue
            if int(row["inj_el_gnd"]) != ground:
                raise ValueError(f"Unexpected ground electrode for drive one in {path.name}.")
            group = (float(row["phi"]), row["datetime"])
            index = int(row["n_sample"])
            key = (*group, index)
            if key in samples:
                raise ValueError(f"Duplicate sample at the selected drive in {path.name}: {key!r}.")
            samples.add(key)
            potentials = np.array([complex(row[electrode]).real for electrode in ELECTRODES])
            if np.isfinite(potentials).all():
                groups[group][index] = potentials
    windows = [np.stack([values[index] for index in sorted(values)[:10]])
               for _, values in sorted(groups.items()) if len(values) >= 10]
    if not windows and not allow_empty:
        raise ValueError(f"No complete ten-sweep example in {path.name}.")
    return np.asarray(windows).reshape(-1, 10, 3), {
        "sha256": sha256(payload).hexdigest(), "bytes": len(payload),
        "groups": len({key[:2] for key in samples}), "complete_windows": len(windows),
        "source": member["path"], "diameter_mm": member["diameter_mm"],
        "radius_mm": member["radius_mm"], "role": member["role"],
    }


def forecast(data, scale, mode):
    steady = mode == "steady"
    prefix = data[:, int(steady):4] / scale
    mean = np.repeat(prefix.mean(axis=1, keepdims=True), 6, axis=1)
    persistence = np.repeat(prefix[:, -1:], 6, axis=1)
    slope_weights = [-.5, 0, .5] if steady else [-.3, -.1, .1, .3]
    slope = np.einsum("h,nhe->ne", slope_weights, prefix)
    tail = 1 - 2.**-np.arange(1, 7)
    trend = mean + ((1 if steady else 1.5) + tail[None, :, None]) * slope[:, None, :]
    scores = np.stack([mean, persistence, trend], axis=-1).reshape(-1, 18, 3)
    anchor = persistence if mode == "latest" else mean
    return scores, anchor.reshape(-1, 18)


def residual_moment(data, mode):
    first = data[:, 3:4] if mode == "latest" else data[:, int(mode == "steady"):4].mean(axis=1, keepdims=True)
    residual = (data[:, 4:] - first).reshape(-1, 18)
    return residual.T @ residual / len(residual)

def expected(array, laws):
    return np.mean(np.sum(array[:, None, :] * laws, axis=2), axis=0)


def score_member(data, scale, moment, mode):
    forecasts, anchor = forecast(data, scale, mode)
    contrast = -2 * (forecasts @ BASIS) / 18
    independent, _ = product(energies(contrast, moment))
    weights, reference, cross, cap, noise, pilot = mean_geometry(contrast, moment, independent)
    optimized = [optimize(draw, matrix, interaction, moment, SLACK)
                 for draw, matrix, interaction in zip(independent, reference, cross)]
    coupled, lower, upper, cuts = map(np.asarray, zip(*optimized))
    np.testing.assert_array_less(-1e-12, coupled)
    for axis in (1, 2):
        np.testing.assert_allclose(independent.reshape(-1, 3, 3).sum(axis=axis),
                                   coupled.reshape(-1, 3, 3).sum(axis=axis), atol=1e-12)
    design = error_matrix(weights, contrast, coupled)
    observed_noise = np.einsum("nj,njio,njio->n", coupled, weights, weights)
    actual_cap = np.linalg.norm(design, ord=2, axis=(1, 2))**2
    np.testing.assert_allclose(observed_noise, noise, atol=1e-13, rtol=1e-10)
    ratios = np.divide(actual_cap, cap, out=np.ones_like(cap), where=cap > 0)
    np.testing.assert_array_less(ratios, 1+SLACK+2e-9)
    actual_pilot = np.einsum("ij,nji->n", moment, design @ design.transpose(0, 2, 1))
    np.testing.assert_allclose(pilot-actual_pilot, lower, atol=1e-13, rtol=1e-9)
    gaps = (upper-lower) / np.maximum(pilot, np.finfo(float).tiny)
    np.testing.assert_array_less(gaps, 1e-5)

    target = data[:, 4:].reshape(-1, 18) / scale
    residual = target - anchor
    full_scores = np.mean((target[:, :, None] - forecasts)**2, axis=1)
    anchor_scores = np.mean((anchor[:, :, None] - forecasts)**2, axis=1)
    draws = anchor_scores[:, None] @ BASIS + np.einsum("njio,nji->njo", weights, residual[:, MASKS])
    true = full_scores @ BASIS
    np.testing.assert_allclose(true, anchor_scores @ BASIS + np.einsum("nio,ni->no", contrast, residual),
                               atol=2e-12, rtol=1e-10)
    left = independent.reshape(-1, 3, 3).sum(axis=2)
    right = independent.reshape(-1, 3, 3).sum(axis=1)
    for mask_index, indices in enumerate(MASKS):
        pi = np.where(indices < 9, left[:, mask_index//3, None], right[:, mask_index%3, None])
        y, z = target[:, indices, None], anchor[:, indices, None]
        f = forecasts[:, indices]
        adjusted = anchor_scores + np.sum(((y-f)**2 - (z-f)**2)/pi[:, :, None], axis=1)/18
        np.testing.assert_allclose(draws[:, mask_index], adjusted @ BASIS, atol=5e-12, rtol=1e-10)
    laws = np.stack([independent, coupled], axis=1)
    np.testing.assert_allclose(np.einsum("nmj,njo->nmo", laws, draws),
                               np.broadcast_to(true[:, None], draws[:, :2].shape), atol=5e-12, rtol=1e-10)
    np.testing.assert_allclose(np.einsum("nmj,njio->nmo", laws, weights),
                               np.broadcast_to(contrast.sum(axis=1)[:, None], (len(data), 2, 2)), atol=2e-12)
    error = np.sum((draws-true[:, None])**2, axis=2)
    winner = np.argmin(draws @ BASIS.T, axis=-1)
    regret = np.take_along_axis(full_scores, winner, axis=1) - np.min(full_scores, axis=1, keepdims=True)
    product_mse, coupled_mse = expected(error, laws)
    product_regret, coupled_regret = expected(regret, laws)
    return dict(product_mse=float(product_mse), coupled_mse=float(coupled_mse),
                product_regret=float(product_regret), coupled_regret=float(coupled_regret),
                product_pilot=float(pilot.mean()), coupled_pilot=float(actual_pilot.mean()),
                max_residual_cap_ratio=float(ratios.max()), max_relative_pilot_gap=float(gaps.max()),
                max_solver_iterations=int(cuts.max()), mean_four_loss=float(full_scores[:, 0].mean()),
                persistence_loss=float(full_scores[:, 1].mean()), trend_loss=float(full_scores[:, 2].mean()))


def paired_summary(pilot, heldout, mode):
    rng = np.random.default_rng(885137)
    fields = ("product_mse", "coupled_mse")
    strata = np.array([[[row[field] for field in fields] for row in heldout if row["diameter_mm"] == diameter]
                       for diameter in (30, 40)])
    radii = 3 if mode == "steady" else 6
    if strata.shape != (2, radii, 2):
        raise ValueError("Held-out paired cluster cells differ from the lock.")
    samples = np.stack([cluster[rng.integers(0, radii, (50000, radii))].mean(axis=1)
                        for cluster in strata]).mean(axis=0)
    interval = np.quantile(samples[:, 1]/samples[:, 0], [.025, .975])
    mean = strata.mean(axis=(0, 1))
    ratio = mean[1] / mean[0]
    alpha = 1 - ratio
    alpha_interval = 1 - interval[::-1]
    pilot_mse = np.array([[row[field] for field in fields] for row in pilot]).mean(axis=0)
    pilot_alpha = max(0., 1-pilot_mse[1]/pilot_mse[0])
    heldout_at_pilot = mean[0]*(1-pilot_alpha)/mean[1]
    result = {
        "heldout_diameters_mm": [30, 40], "heldout_radius_files": len(heldout),
        "heldout_windows": sum(row["complete_windows"] for row in heldout),
        "pilot_windows": sum(row["complete_windows"] for row in pilot),
        "heldout_mse": dict(zip(fields, map(float, mean))),
        "coupled_over_optimized_independent_mse": float(ratio),
        "paired_radius_cluster_interval": interval.tolist(),
        "coupling_improves_radius_files": int((strata[:, :, 1] < strata[:, :, 0]).sum()),
        "object_mse_ratio": (strata[:, :, 1].mean(axis=1)/strata[:, :, 0].mean(axis=1)).tolist(),
        "implied_equal_precision_full_upgrade_fraction": float(alpha),
        "equal_precision_full_upgrade_fraction_interval": alpha_interval.tolist(),
        "pilot_locked_product_full_upgrade_fraction": float(pilot_alpha),
        "heldout_mse_ratio_pilot_upgraded_product_over_coupled": float(heldout_at_pilot),
        "max_residual_cap_ratio": max(row["max_residual_cap_ratio"] for row in heldout),
        "max_relative_pilot_gap": max(row["max_relative_pilot_gap"] for row in heldout),
    }
    for label, amount, extra in (("scalars", 6, 12), ("bytes", 52, 96),
                                 ("bytes_with_context", 52+24*(3 if mode == "steady" else 4), 96)):
        cost = amount + extra*np.maximum(0, np.r_[alpha, alpha_interval])
        result[f"coupled_{label}"] = amount
        result[f"interpolated_independent_{label}"] = float(cost[0])
        result[f"interpolated_independent_{label}_interval"] = cost[1:].tolist()
        result[f"coupled_{label}_saved_fraction"] = float(1-amount/cost[0])
    for key in ("product_regret", "coupled_regret", "mean_four_loss", "persistence_loss", "trend_loss"):
        result[key] = float(np.mean([row[key] for row in heldout]))
    return result


def evaluate(pilot_inputs, test_inputs, mode, common_scale=None):
    moment = np.mean([residual_moment(data, mode) for data, _ in pilot_inputs], axis=0)
    scale = np.sqrt(moment.trace()/len(moment)) if common_scale is None else common_scale
    moment /= scale**2
    pilot = [dict(**metadata, **score_member(data, scale, moment, mode)) for data, metadata in pilot_inputs]
    heldout = [dict(**metadata, **score_member(data, scale, moment, mode)) for data, metadata in test_inputs]
    summary = paired_summary(pilot, heldout, mode)
    summary["normalization_scale_in_raw_units"] = float(scale)
    return pilot + heldout, summary


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path, summary):
    payload = json.dumps(summary, indent=2, allow_nan=False)
    path.write_text(payload + "\n")
    print(payload, flush=True)


def main():
    members = json.loads(LOCK.read_text())["members"]
    pilot_inputs = [read_member(member) for member in members if member["role"] == "pilot"]
    initial_inputs = [read_member(member) for member in members if member["role"] == "test"]
    rows, initial = evaluate(pilot_inputs, initial_inputs, "initial")
    write_rows(OUT / "native_sciospec_files.csv", rows)
    write_summary(OUT / "native_sciospec.json", initial)

    steady_members = json.loads(STEADY_LOCK.read_text())["members"]
    steady_rows, steady = evaluate(pilot_inputs, [read_member(member) for member in steady_members], "steady")
    anchor_rows, latest = evaluate(pilot_inputs, initial_inputs, "latest", initial["normalization_scale_in_raw_units"])
    write_rows(OUT / "native_sciospec_controls.csv",
               [dict(variant="steady", **row) for row in steady_rows] +
               [dict(variant="latest", **row) for row in anchor_rows])
    write_summary(OUT / "native_sciospec_controls.json", {"steady": steady, "latest": latest})


if __name__ == "__main__":
    main()
