"""Exact noise-neutral native coupling and its exploratory two-domain replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hydraulic_guard import FIT, records
from hydraulic_guard_replay import second_parse
from joint_decode import MASKS, inverse_probability_weights, native_probabilities
from joint_decode_data import NOAA_DATA, read_weather
from joint_decode_experiment import forecast, locked_file
from native_minimax import local_errors, noise_neutral_coupling
from spectral_guard import error_matrix
from spectral_guard_experiment import members


RESULTS = Path("results/icml")
TABLE = RESULTS / "native_noise_sources.csv"
SUMMARY = RESULTS / "native_noise.json"


def score(source, fit, moments):
    C = np.array(moments["covariance"])[:18, :18]
    prediction = forecast(source, fit)[:, :18]
    d = (prediction-source.persistence[:, :18])/9
    residual = source.future[:, :18]-prediction-moments["center"][:18]
    before = native_probabilities(d, C)
    after = np.stack([noise_neutral_coupling(g, p, C) for g, p in zip(d, before)])
    for axis in (1, 2):
        np.testing.assert_allclose(before.reshape(-1, 3, 3).sum(axis=axis),
                                   after.reshape(-1, 3, 3).sum(axis=axis), atol=1e-12, rtol=0.)
    weight = inverse_probability_weights(d, before)
    masked = (weight*residual[:, MASKS]).sum(axis=2)
    error = masked - (d*residual).sum(axis=1)[:, None]
    np.testing.assert_allclose((after*error).sum(axis=1), 0., atol=1e-11, rtol=0.)
    before_root = error_matrix(weight, d, before)
    after_root = error_matrix(weight, d, after)
    before_H = before_root@before_root.transpose(0, 2, 1)
    after_H = after_root@after_root.transpose(0, 2, 1)
    before_cap = np.linalg.eigvalsh(before_H)[:, -1]
    after_cap = np.linalg.eigvalsh(after_H)[:, -1]
    ratio = np.divide(after_cap, before_cap, out=np.ones_like(before_cap), where=before_cap > 0)
    np.testing.assert_allclose(ratio, 1., atol=5e-10, rtol=0.)
    noise = (weight**2).sum(axis=2)
    noise_change = ((before-after)*noise).sum(axis=1)
    np.testing.assert_allclose(noise_change, 0., atol=1e-11, rtol=0.)
    pilot_change = np.einsum("ij,nij->n", C, before_H-after_H)
    if pilot_change.min() < -1e-12:
        raise ValueError("Coupling increased calibrated risk")
    return {"sse_baseline": float(np.mean((before*error**2).sum(axis=1))),
            "sse_coupling": float(np.mean((after*error**2).sum(axis=1))),
            "max_worst_ratio": float(ratio.max()), "max_noise_difference": float(np.max(np.abs(noise_change))),
            "mean_pilot_gain": float(pilot_change.mean())}


def summaries(table):
    out = {"exploratory": True}
    rng = np.random.default_rng(404180)
    for domain, data in table.groupby("domain", sort=True):
        grouped = data.groupby("group").mean(numeric_only=True)
        loss = grouped[["sse_baseline", "sse_coupling"]].to_numpy()
        means = loss.mean(axis=0)
        sampled = loss[rng.integers(len(loss), size=(50_000,len(loss)))].mean(axis=1)
        out[domain] = {
            "groups": len(grouped), "windows": int(data.windows.sum()),
            "audit_rmse_inverse_probability": float(np.sqrt(means[0])),
            "audit_rmse_noise_neutral": float(np.sqrt(means[1])),
            "ratio": float(np.sqrt(means[1]/means[0])),
            "ratio_group_interval": np.quantile(np.sqrt(sampled[:, 1]/sampled[:, 0]), [.025,.975]).tolist(),
            "groups_improved": int(np.sum(loss[:, 1] < loss[:, 0])),
            "max_worst_ratio": float(data.max_worst_ratio.max()),
            "max_noise_difference": float(data.max_noise_difference.max()),
        }
    payload = json.dumps(out, indent=2, allow_nan=False) + "\n"
    SUMMARY.write_text(payload)
    print(payload, end="")


def replay():
    weather = json.loads(locked_file("weather").read_text())
    rows = []
    for region, station, year in members():
        record = read_weather(NOAA_DATA/f"{station}h{year}.txt.gz", region, station, year)
        rows.append({"domain": "weather", "group": region, "source": f"{station}-{year}",
                     "windows": len(record.future), **score(record, weather["model"], weather["moments"])})
    pressure = json.loads(FIT.read_text())
    labels, values = second_parse(pressure)
    for index, phase in enumerate(pressure["phases"]):
        for record in records(values[:, index], np.asarray(labels), np.array(phase["template"])):
            setting = record.metadata["profile"]
            rows.append({"domain": "hydraulic", "group": setting, "source": f"phase-{index}",
                         "windows": len(record.future), **score(record, phase["regressor"], phase["moments"])})
    table = pd.DataFrame(rows)
    table.to_csv(TABLE, index=False)
    summaries(table)


def oracle():
    import cvxpy as cp

    rng = np.random.default_rng(68194)
    rows = []
    for case in range(32):
        d = rng.normal(size=18)
        p, q = rng.dirichlet([2, 2, 2], size=2)
        independent = p[:, None]*q
        X = rng.normal(size=(18, 18))
        C = X@X.T/18
        x, y = local_errors(d[:9], p), local_errors(d[9:], q)
        H, G = (x*p)@x.T, (y*q)@y.T
        e, U = np.linalg.eigh(H)
        f, V = np.linalg.eigh(G)
        limit = max(e[-1], f[-1])
        a, b = e < (1-1e-10)*limit, f < (1-1e-10)*limit
        free_left, free_right = U[:, a], V[:, b]
        X, Y = free_left.T@x, free_right.T@y
        weight = x.T@C[:9, 9:]@y

        Q = cp.Variable((3, 3), nonneg=True)
        cross = x@(Q-independent)@y.T
        free_cross = X@(Q-independent)@Y.T
        M = cp.bmat([[np.diag(limit-e[a]), -free_cross], [-free_cross.T, np.diag(limit-f[b])]])
        constraints = [cp.sum(Q, axis=1) == p, cp.sum(Q, axis=0) == q, M/limit >> 0]
        if (~a).any():
            constraints.append(U[:, ~a].T@cross/limit == 0)
        if (~b).any():
            constraints.append(cross@V[:, ~b]/limit == 0)
        scale = np.linalg.norm(weight)
        objective = cp.sum(cp.multiply(weight/scale, Q-independent))
        problem = cp.Problem(cp.Minimize(objective), constraints)
        problem.solve(solver=cp.CLARABEL, tol_feas=1e-9, tol_gap_abs=1e-9, tol_gap_rel=1e-9)
        formula = noise_neutral_coupling(d, independent.ravel(), C).reshape(3, 3)
        actual = np.sum(weight*(formula-independent))/scale
        assert problem.status == cp.OPTIMAL
        rows.append({"case": case, "objective_disk": float(actual), "objective_sdp": float(problem.value),
                     "absolute_normalized_gap": float(abs(problem.value-actual))})
    df = pd.DataFrame(rows)
    assert df.absolute_normalized_gap.max() <= 5e-8
    df.to_csv(RESULTS/"native_noise_oracle.csv", index=False)
    print(len(df), "cone checks", df.absolute_normalized_gap.max())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("test", "stats", "oracle"))
    stage = p.parse_args().stage
    if stage == "test":
        replay()
    elif stage == "stats":
        summaries(pd.read_csv(TABLE, float_precision="round_trip"))
    else:
        oracle()
