"""Verify the four-variable design using raw observations and a conic comparison."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from joint_decode_replay import parse_weather
from native_exchange import optimize
from native_exchange_physical import REDUCED
from native_exchange_weather import ALGORITHMS, LOCK, OUT, SLACK, members, station_table
from native_menu import probabilities
from native_menu_replay import BASIS, predict
from native_menu_weather import scenario, sources
from native_slack import LAW, geometry, ray
from native_slack_check import enumerate_errors
from native_slack_weather import read_locks
from ndbc_deployment import ROOT
from twin_native_noise import ARCHIVE, FIT
from twin_native_replay import read as read_physical


def oracle():
    rng = np.random.default_rng(31798)
    d = np.zeros((18, 2))
    d[:3] = [[1., 0.], [-.5, np.sqrt(3)/2], [-.5, -np.sqrt(3)/2]]
    d[9:12, 0] = .5
    d[12:15, 1] = .5
    x = rng.normal(size=(18, 18))
    data = [("equilateral", d, np.full(9, 1/9), x @ x.T / 18)]
    for source in sources([("north", "44011", 2024), ("west", "41004", 2024)]):
        covariance, _, contrast, *_ = scenario(source, *read_locks())
        for i in (0, 10, 30, 100):
            d = contrast[i]
            data.append((f"{source.metadata['source']}-{i}", d, probabilities(d[None], covariance)[0], covariance))
    target = pd.read_csv(OUT/"native_slack_oracle.csv").set_index(["case","relative_slack"])
    checks = []
    for key, d, p, M in data:
        _, h, cross = geometry(d[None], p[None])
        for slack in (.0001, .001, .01, .05):
            _, lower, upper, iterations = optimize(p, h[0], cross[0], M, slack)
            reference = target.loc[key, slack].cone_optimal_gain
            assert lower <= reference*(1+2e-7) and upper >= reference*(1-2e-7)
            checks.append({"case": key, "slack": slack, "lower": lower, "upper": upper,
                           "cone_optimum": float(reference), "iterations": iterations})
    payload = json.dumps(checks, indent=2, allow_nan=False)+"\n"
    (OUT/"native_exchange_oracle.json").write_text(payload)
    print(len(checks), "independent cone optima bracketed.")


def audit(truth, full_f, reduced_f, past, full, row):
    forecasts = np.stack((past, reduced_f, full_f), axis=2)
    a = truth[:, :18]
    f = forecasts[:, :18]
    residual = a - f[:, :, 2] - np.asarray(full["moments"]["center"])[:18]
    losses = np.mean((a[:, :, None]-f)**2, axis=1)
    moment = np.asarray(full["moments"]["covariance"])[:18, :18]
    sample, observed_caps = [], []
    for estimate, r, loss in zip(f, residual, losses):
        d = -estimate @ BASIS / 9
        p = probabilities(d[None], moment)[0]
        err, h, _ = enumerate_errors(d, p)
        atoms = err @ err.transpose(0, 2, 1)
        c = np.einsum("km,mij->kij", LAW.reshape(4, 9), atoms)[:, :9, 9:]
        changed, *_ = optimize(p, h, c, moment, SLACK)
        old, *_ = ray(p, h, c, moment, np.array([SLACK]))
        mix = np.vstack((p, old, changed))
        error = err.transpose(0, 2, 1) @ r
        index = np.argmin((loss @ BASIS + error) @ BASIS.T, axis=1)
        sq = np.einsum("mi,mi->m", error, error)
        sample.append([mix@sq, mix@(loss[index]-loss.min())])
        cov = np.einsum("m,mij->ij", changed, atoms)
        observed_caps.append(np.linalg.eigvalsh(cov)[-1]/np.linalg.eigvalsh(h)[-1])
    values = np.mean(sample, axis=0)
    ref = np.array([[row[f"{stat}_{method}"] for method in ALGORITHMS] for stat in ("mse", "regret")])
    np.testing.assert_allclose(values, ref, rtol=2e-5, atol=1e-10)
    assert len(sample) == row.windows and max(observed_caps) <= 1.01+5e-10
    return {"source": row.source, "windows": len(sample),
            "max_mse_discrepancy": float(np.max(abs(values[0]-ref[0]))),
            "max_regret_discrepancy": float(np.max(abs(values[1]-ref[1]))),
            "max_worst_variance_ratio": float(max(observed_caps))}


def verify_weather():
    frame = pd.read_csv(station_table("weather"), float_precision="round_trip").set_index("source", drop=False)
    lock, full = read_locks()
    picked = {}
    for region, site, year in members():
        row = frame.loc[f"{site}-{year}"]
        if row.windows and region not in picked:
            x, p, y, _ = parse_weather(ROOT/f"{site}h{year}.txt.gz", year)
            f = predict(x, p, full["model"])
            g = predict(x[:, [0,1,2,9,10,11,12]], p, lock["reduced_model"])
            picked[region] = audit(y, f, g, p, full, row)
            if len(picked) >= 2:
                break
    assert len(picked) == 2
    return list(picked.values())


def verify_physical():
    frame = pd.read_csv(station_table("physical"), float_precision="round_trip")
    previous, lock = json.loads(FIT.read_text()), json.loads(REDUCED.read_text())
    logs = []
    with ZipFile(ARCHIVE) as archive:
        names = {Path(name).name: name for name in archive.namelist()}
        for _, board in frame[frame.windows>0].groupby("board"):
            row = board.iloc[0]
            raw = (read_physical(archive, names[row.source])-previous["mean"])/previous["std"]
            x = np.stack([np.r_[a[5], (a[:5]-a[5]).ravel()] for a in raw])
            y = np.stack([np.r_[a[6:9,:3].ravel(), a[6:9,3:].ravel(), a[9:].ravel()] for a in raw])
            p = np.stack([np.r_[np.tile(a[5,:3],3),np.tile(a[5,3:],3),np.tile(a[5],3)] for a in raw])
            f = predict(x, p, previous["model"])
            g = predict(x[:, :6], p, lock["reduced_model"])
            logs.append(audit(y, f, g, p, previous, row))
    assert len(logs) == 3
    return logs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("oracle", "weather", "physical"))
    stage = parser.parse_args().stage
    if stage == "oracle":
        oracle()
    else:
        rows = verify_weather() if stage == "weather" else verify_physical()
        payload = json.dumps(rows, indent=2, allow_nan=False)+"\n"
        (OUT/f"native_exchange_{stage}_replay.json").write_text(payload)
        print(payload, end="")
