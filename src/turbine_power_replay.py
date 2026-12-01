"""Independently verify the turbine power target and issued forecast split."""

import json

import h5py
import numpy as np
import pandas as pd

from turbine_power import FIT, PILOT, OUT
from turbine_source import APC, DATA, STAGES


def sample_run(run):
    # The experiment stores uniform 250 Hz probe samples alongside a 2.5 kHz
    # master time. Independently reshape by the integer sampling ratio.
    with h5py.File(DATA / f"DATA_test_{run}.nc", "r") as record:
        time = record["Time"][::10]
        signals = [record["WTsData"][f"WT{i}"]["Power"]["Meas"][:] for i in range(1, 4)]
        tunnel = record["WindTunnelData"]
        signals.extend((tunnel["PitotVelocity"][:], tunnel["TurntableAngle"][:]))
    samples = np.stack(signals, axis=1).astype(float)
    end = len(samples) // 1000 * 1000
    np.testing.assert_allclose(
        time[:end] - time[0], np.arange(end) / 250, atol=2e-8, rtol=0
    )
    blocks = samples[:end].reshape(-1, 8, 125, 5).mean(axis=2)
    clean = np.isfinite(blocks).all(axis=(1, 2))
    kept = blocks[clean]
    return kept[:, 0:6, :], kept[:, 6:, :3], np.flatnonzero(clean)


def independent_fit(sample, fit):
    x = np.concatenate([problem[0] for problem in sample])
    y = np.concatenate([problem[1] for problem in sample])
    features = x.reshape(len(x), -1)
    offsets = (y - x[:, [-1], :3]).reshape(len(y), 6)
    features = (features - features.mean(axis=0)) / features.std(axis=0)
    inter = offsets.mean(axis=0)
    a = np.vstack((features, np.sqrt(0.01 * len(x)) * np.eye(len(features[0]))))
    b = np.vstack((offsets - inter, np.zeros((len(features[0]), 6))))
    coefficient = np.linalg.lstsq(a, b, rcond=None)[0]
    np.testing.assert_allclose(coefficient, fit["coefficients"], atol=3e-10, rtol=0)
    np.testing.assert_allclose(inter, fit["offset"], atol=3e-12, rtol=0)
    return float(np.max(abs(coefficient - np.asarray(fit["coefficients"]))))


def independent_score(history, observed, fit):
    h = history.reshape(len(history), -1)
    z = (h - fit["center"]) / fit["scale"]
    pred = (
        np.einsum("ij,jk->ik", z, np.asarray(fit["coefficients"])) + fit["offset"]
    ).reshape(-1, 2, 3)
    base = history[:, [-1], :3]
    fore = base + pred
    return (
        ((observed - base) ** 2).mean((1, 2)) - ((observed - fore) ** 2).mean((1, 2)),
        observed - (base + fore) / 2,
    )


def audit_panels(measured, ids, filename, fit):
    saved = pd.read_csv(filename)
    max_panel = 0.0
    maximum = 0
    for run in ids:
        history, observed, positions = measured[run]
        target, _ = independent_score(history, observed, fit)
        matching = saved[saved.run == run]
        n = len(matching)
        dense = target[: n * 12].reshape(n, 12).mean(axis=1)
        np.testing.assert_array_equal(matching.start, positions[: n * 12 : 12])
        np.testing.assert_allclose(dense, matching.dense_gap, atol=5e-11)
        max_panel = max(max_panel, float(np.max(np.abs(dense - matching.dense_gap))))
        maximum += n
    counts = [int(saved[f"n{k}"].sum()) for k in range(4)]
    assert sum(k * c for k, c in enumerate(counts)) == maximum * 12
    return dict(panels=maximum, max_panel_gap_discrepancy=max_panel)


def main():
    fit = json.loads(FIT.read_text())
    lock = json.loads(PILOT.read_text())
    measured = {
        run: sample_run(run) for group in (*STAGES.values(), APC) for run in group
    }
    audit = independent_fit([measured[k] for k in STAGES["fit"]], fit)
    residual = np.concatenate(
        [
            independent_score(*measured[k][:2], fit)[1].reshape(-1, 6)
            for k in STAGES["pilot"]
        ]
    )
    center = residual.mean(axis=0)
    cov = (residual - center).T @ (residual - center) / len(residual)
    np.testing.assert_allclose(center, lock["residual_mean"], atol=4e-12)
    np.testing.assert_allclose(cov, lock["residual_cov"], atol=5e-11)
    primary = audit_panels(
        measured, STAGES["test"], OUT / "turbine_test_panels.csv", fit
    )
    transfer = audit_panels(measured, APC, OUT / "turbine_apc_panels.csv", fit)
    result = dict(
        primary=primary,
        transfer=transfer,
        max_ridge_coefficient_discrepancy=audit,
        covariance_discrepancy=float(np.max(abs(cov - lock["residual_cov"]))),
    )
    (OUT / "turbine_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
