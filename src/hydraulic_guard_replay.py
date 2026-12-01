"""Independently reparse every held-out hydraulic cycle and reconstruct its scores."""

import csv
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from hydraulic_guard import ARCHIVE, FIT, TABLE
from joint_decode import MASKS, native_probabilities
from native_minimax import guarded_weights
from spectral_guard_check import bisect, geometry, probabilities


OUT = Path("results/icml/hydraulic_guard_replay.json")


def second_parse(lock):
    offsets = np.array([[i + t for t in (60, 70, 80, 95, 110, 125, 140, 155, 170)]
                        for i in range(0, 6000, 600)])
    with ZipFile(ARCHIVE) as z:
        entries = {Path(name).name: name for name in z.namelist()}
        with TextIOWrapper(z.open(entries["profile.txt"]), encoding="ascii") as f:
            metadata = [tuple(int(x) for x in row.split()) for row in f]
        groups = [",".join(str(x) for x in row[:4]) for row in metadata]
        known = set(lock["split"]["test"])
        selected = [index for index, group in enumerate(groups) if group in known]
        pressure = np.empty((len(selected), 10, 9, 6))
        positions = dict(zip(selected, range(len(selected))))
        for col in range(6):
            with TextIOWrapper(z.open(entries[f"PS{col+1}.txt"]), encoding="ascii") as f:
                for index, line in enumerate(f):
                    if index not in positions:
                        continue
                    values = next(csv.reader([line.rstrip("\n\r\t")], delimiter="\t"))
                    assert len(values) == 6000
                    sampled = [float(values[i]) for i in offsets.ravel()]
                    pressure[positions[index], :, :, col] = np.array(sampled).reshape(10, 9)
    return [groups[i] for i in selected], (pressure-lock["means"])/lock["scales"]


def episode(data, phase, covariance, moment):
    x = np.r_[data[2], data[0]-data[2], data[1]-data[2]]
    model = phase["regressor"]
    template = np.array(phase["template"][:18])
    ridge = template + np.array(model["intercept"][:18])
    ridge += ((x-model["feature_mean"])/model["feature_std"])@np.array(model["slope"])[:, :18]
    y = np.r_[data[3:6, :3].ravel(), data[3:6, 3:].ravel()]
    anchor = ridge + phase["moments"]["center"][:18]
    true_gap = np.mean(np.square(y-template)-np.square(y-ridge))
    anchor_gap = np.mean(np.square(anchor-template)-np.square(anchor-ridge))
    d = (ridge-template)/9
    p = probabilities(d, covariance)
    _, initial, top, U, Z, response, target = geometry(d, p, moment, grouped=True)
    shift = np.einsum("n,nij->ij", Z@(Z.T@target), response)
    guarded = initial + bisect(initial, top, U, shift)*shift
    residual = y-anchor
    scores = anchor_gap+d@residual + np.vstack([initial.T@residual, guarded.T@residual])/np.sqrt(p)
    identity = np.max(np.abs(scores@p-true_gap))
    worst_ratio = np.linalg.norm(guarded, ord=2)**2/top
    return ((scores-true_gap)**2)@p, float(identity), float(worst_ratio), d, residual


def check():
    lock = json.loads(FIT.read_text())
    labels, data = second_parse(lock)
    reference = pd.read_csv(TABLE).set_index("profile")
    by_profile = {k: [] for k in reference.index}
    max_bias, max_ratio, max_discrepancy = 0., 0., 0.
    for i, phase in enumerate(lock["phases"]):
        cov = np.array(phase["moments"]["covariance"])[:18, :18]
        regularized = cov + .05*np.trace(cov)/len(cov)*np.eye(len(cov))
        episodes = [episode(window, phase, cov, regularized) for window in data[:, i]]
        mse, bias, ratio, d, residual = [np.asarray(x) for x in zip(*episodes)]
        p = native_probabilities(d, cov)
        w = guarded_weights(d, p, cov)
        exact = (d*residual).sum(axis=1)
        errors = (w*residual[:, MASKS]).sum(axis=2)-exact[:, None]
        np.testing.assert_allclose((p*errors).sum(axis=1), 0., atol=1e-11)
        np.testing.assert_allclose((p*errors**2).sum(axis=1), mse[:, 1], atol=1e-12, rtol=1e-9)
        max_discrepancy = max(max_discrepancy, float(np.max(np.abs((p*errors**2).sum(axis=1)-mse[:, 1]))))
        for label, row in zip(labels, mse):
            by_profile[label].append(row)
        max_bias = max(max_bias, float(bias.max()))
        max_ratio = max(max_ratio, float(ratio.max()))
    corrected = []
    for key, estimates in by_profile.items():
        base = reference.loc[key]
        assert len(estimates) == int(base.windows)
        sse = np.mean(estimates, axis=0)
        np.testing.assert_allclose(sse[0], base.sse_ht, rtol=1e-9, atol=1e-12)
        corrected.append(sse)
    original = reference[["sse_ht", "sse_guard"]].to_numpy()
    assert max_ratio <= 1+5e-10 and max_bias <= 1e-11
    result = {"cycles": len(labels), "windows": 10*len(labels), "profiles": len(by_profile),
              "maximum_window_mse_difference_between_block_solvers": max_discrepancy,
              "maximum_profile_mse_shift_from_sealed_solver": float(np.max(np.abs(corrected-original))),
              "block_solver_audit_rmse": dict(zip(("ht", "guard"), np.sqrt(np.mean(corrected, axis=0)).tolist())),
              "maximum_score_bias": max_bias, "maximum_guarded_worst_ratio": max_ratio}
    payload = json.dumps(result, indent=2) + "\n"
    OUT.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    check()
