"""Independently check full-label scores and the first-sweep contrast."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from native_sciospec_source import LOCK, STEADY_LOCK, csv_path

OUT = Path("results/icml")
LABELS = ["mean_four_loss", "persistence_loss", "trend_loss"]
ELECTRODES = [f"el_{i}" for i in (5, 9, 13)]


def input_windows(member):
    path = csv_path(member)
    part = pd.read_csv(path, usecols=["n_sample", "datetime", "phi", "inj_el_vcc", "inj_el_gnd", *ELECTRODES])
    selected = part.query("inj_el_vcc == 1 and inj_el_gnd == 2")
    if selected.duplicated(["phi", "datetime", "n_sample"]).any():
        raise ValueError("Duplicate raw sweep in independent reader.")
    samples = []
    for _, group in selected.groupby(["phi", "datetime"]):
        ordered = group.sort_values("n_sample")
        volts = np.array([[complex(entry).real for entry in col] for col in ordered[ELECTRODES].to_numpy().T]).T
        finite = volts[np.isfinite(volts).all(axis=1)]
        if len(finite) >= 10:
            samples.append(finite[:10])
    return sha256(path.read_bytes()).hexdigest(), np.stack(samples)


def full_scores(windows, context, scale):
    n_prefix = 4 - context
    times = np.arange(n_prefix)
    issued_at = n_prefix - 1
    predictors = []
    for window in windows:
        before = window[context:4] / scale
        after = window[4:] / scale
        fitted = np.linalg.lstsq(np.column_stack([np.ones(n_prefix), times]), before, rcond=None)[0]
        trend_times = issued_at + np.array([1 - 2.**-h for h in range(1, 7)])
        model = np.stack([np.broadcast_to(before.mean(axis=0), after.shape),
                          np.broadcast_to(before[-1], after.shape),
                          np.column_stack([np.ones(6), trend_times]) @ fitted])
        predictors.append(np.mean((model - after)**2, axis=(1, 2)))
    return np.stack(predictors)


def check(rows, raw, context, scale):
    winners = np.zeros(3, dtype=np.int64)
    errors, transients, large = [], [], 0
    for _, row in rows.iterrows():
        digest, windows = raw[row.source]
        assert digest == row.sha256 and len(windows) == row.complete_windows
        losses = full_scores(windows, context, scale)
        delta = losses.mean(axis=0) - row[LABELS].to_numpy(float)
        errors.append(float(np.max(np.abs(delta))))
        np.testing.assert_allclose(delta, 0., atol=4e-11)
        if row.role != "test":
            continue
        winners += np.bincount(losses.argmin(axis=1), minlength=3)
        jump = windows[:, 0] - windows[:, 1:4].mean(axis=1)
        norm2 = np.sum(jump**2, axis=1)
        transient = norm2 > 0
        transients.extend(3 * jump[transient].mean(axis=1)**2 / norm2[transient])
        settled = np.sum((windows[:, 2:4]-windows[:, 1:3])**2, axis=(1, 2)) / 2
        large += int((norm2 > 100 * settled).sum())
    return {"reference_wins": dict(zip(["mean", "persistence", "trend"], map(int, winners))),
            "median_first_jump_fraction_common_mode": float(np.median(transients)),
            "first_jump_over_ten_times_subsequent_rms_windows": large,
            "max_absolute_reference_loss_discrepancy": max(errors)}


def main():
    sources = {member["path"]: input_windows(member)
               for lock in (LOCK, STEADY_LOCK) for member in json.loads(lock.read_text())["members"]}
    initial = json.loads((OUT / "native_sciospec.json").read_text())
    controls = json.loads((OUT / "native_sciospec_controls.json").read_text())
    first = pd.read_csv(OUT / "native_sciospec_files.csv")
    control_rows = pd.read_csv(OUT / "native_sciospec_controls.csv")
    steady = control_rows.loc[control_rows.variant == "steady"]
    stable = check(steady, sources, 1, controls["steady"]["normalization_scale_in_raw_units"])
    initial_check = check(first, sources, 0, initial["normalization_scale_in_raw_units"])
    np.testing.assert_allclose(control_rows.loc[control_rows.variant == "latest", LABELS].to_numpy(),
                               first[LABELS].to_numpy(), atol=1e-12, rtol=1e-10)
    initial_mse = initial["heldout_mse"]
    latest_mse = controls["latest"]["heldout_mse"]
    cost_identity = (controls["steady"]["interpolated_independent_bytes"] - 52) / 96
    np.testing.assert_allclose(cost_identity, max(0., 1-controls["steady"]["coupled_over_optimized_independent_mse"]))
    result = {"initial": initial_check, "steady": stable,
              "latest_anchor_product_over_initial_product_mse": latest_mse["product_mse"]/initial_mse["product_mse"],
              "latest_anchor_product_over_initial_coupled_mse": latest_mse["product_mse"]/initial_mse["coupled_mse"]}
    payload = json.dumps(result, indent=2, allow_nan=False)
    (OUT / "native_sciospec_check.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
