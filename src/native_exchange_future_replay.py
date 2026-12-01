"""Recompute later decisions with explicit residual prediction and mask enumeration."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from joint_decode_replay import parse_weather
from native_exchange import optimize
from native_exchange_physical import REDUCED
from native_exchange_weather import ALGORITHMS, LOCK, OUT, SLACK, station_table
from native_menu import probabilities
from native_menu_replay import BASIS, MASKS, predict
from native_slack import LAW, ray
from native_slack_check import enumerate_errors
from native_slack_weather import read_locks
from ndbc_deployment import ROOT
from twin_native_noise import ARCHIVE, FIT
from twin_native_replay import read as read_physical


def verify(trained, y, f, g, p, support, row):
    forecast = np.stack((p, g, f), axis=2)
    cov = np.asarray(trained["moments"]["covariance"])
    center = np.asarray(trained["moments"]["center"])
    anchor = f + center
    observed = y - anchor
    true_loss = np.mean((y[:, 18:, None]-forecast[:, 18:])**2, axis=1)
    later_anchor = np.mean((anchor[:, 18:, None]-forecast[:, 18:])**2, axis=1) @ BASIS
    true_audit = np.mean((y[:, :18, None]-forecast[:, :18])**2, axis=1) @ BASIS
    audit_d = -forecast[:, :18] @ BASIS / 9
    later_d = -2*forecast[:, 18:] @ BASIS / (len(cov)-18)
    cov_a = cov[:18, :18]
    marginal = probabilities(audit_d, cov_a)
    jitter = np.trace(cov)/len(cov)*1e-6
    transport = [cov[18:, mask] @ np.linalg.inv(cov[np.ix_(mask,mask)] + jitter*np.eye(len(mask)))
                 for mask in MASKS]
    records = []
    for j, (d, q) in enumerate(zip(audit_d, marginal)):
        error, known, _ = enumerate_errors(d, q)
        atoms = error @ error.transpose(0, 2, 1)
        cross = np.einsum("km,mij->kij", LAW.reshape(4, 9), atoms)[:, :9, 9:]
        opt, *_ = optimize(q, known, cross, cov_a, SLACK)
        original, *_ = ray(q, known, cross, cov_a, np.array([SLACK]))
        laws = np.vstack((q, original, opt))
        sums = np.zeros((9, 2))
        for k, mask in enumerate(MASKS):
            audit = true_audit[j] + error[k].T @ observed[j, :18]
            predicted = later_anchor[j] + np.r_[1., audit] @ support
            conditional = later_anchor[j] + (transport[k] @ observed[j, mask]) @ later_d[j]
            picks = np.argmin(np.stack((predicted, conditional)) @ BASIS.T, axis=1)
            sums[k] = true_loss[j, picks]-true_loss[j].min()
        records.append(laws @ sums)
    mean = np.mean(records, axis=0)
    expected = np.array([[row[f"{metric}_{alg}"] for alg in ALGORITHMS]
                         for metric in ("later", "direct_later")]).T
    np.testing.assert_allclose(mean, expected, atol=1e-10, rtol=2e-5)
    return {"source":row.source, "windows":len(records),
            "maximum_later_regret_difference":float(np.max(np.abs(mean-expected)))}


def audit_weather(table, selected):
    reduced, full = read_locks()
    support = np.asarray(json.loads(LOCK.read_text())["later_mapping"])
    result = []
    for item in selected:
        source = item["source"]
        site, year = source.split("-")
        x, p, y, _ = parse_weather(ROOT/f"{site}h{year}.txt.gz", int(year))
        f = predict(x, p, full["model"])
        g = predict(x[:, [0,1,2,9,10,11,12]], p, reduced["reduced_model"])
        result.append(verify(full, y, f, g, p, support, table.loc[source]))
    return result


def audit_physical(table, selected):
    full, reduced = json.loads(FIT.read_text()), json.loads(REDUCED.read_text())
    support = np.asarray(reduced["later_mapping"])
    result = []
    with ZipFile(ARCHIVE) as archive:
        paths = {Path(path).name: path for path in archive.namelist()}
        for item in selected:
            source = item["source"]
            r = (read_physical(archive, paths[source])-full["mean"])/full["std"]
            past = r[:, 5]
            x = np.column_stack((past, (r[:, :5]-past[:, None]).reshape(len(r), 30)))
            y = np.column_stack((r[:, 6:9, :3].reshape(len(r), 9), r[:, 6:9, 3:].reshape(len(r), 9),
                                 r[:, 9:].reshape(len(r), 18)))
            p = np.column_stack((np.tile(past[:, :3], (1,3)), np.tile(past[:, 3:], (1,3)),
                                 np.tile(past, (1,3))))
            f = predict(x, p, full["model"])
            g = predict(x[:, :6], p, reduced["reduced_model"])
            result.append(verify(full, y, f, g, p, support, table.loc[source]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("weather", "physical"))
    domain = parser.parse_args().domain
    table = pd.read_csv(station_table(domain), float_precision="round_trip").set_index("source", drop=False)
    selected = json.loads((OUT/f"native_exchange_{domain}_replay.json").read_text())
    results = (audit_weather if domain=="weather" else audit_physical)(table, selected)
    assert all(item["windows"] == row["windows"] for item, row in zip(selected, results))
    payload = json.dumps(results, indent=2, allow_nan=False) + "\n"
    (OUT/f"native_exchange_{domain}_future_replay.json").write_text(payload)
    print(payload, end="")
