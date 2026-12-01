"""Prepare a held-out panel of forecast comparisons and lock calibration by activity."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.io import loadmat

from acoustic_audit import seal
from channel_spectrum import lifted, rank_two_biased
from sensor_transfer import FIT, predict
from wake_stats import OUT

RAW = Path("data/packet_value/usc_had/source.zip")
URL = "https://sipi.usc.edu/had/USC-HAD.zip"
SHA = "7b9c1ff39aa5a7055656aa2dbdbb17283a9f1abcf467a8605ec5315b67111341"
CAL = {1, 4, 7, 10}
LOCK = OUT / "panel_pilot.json"
RULES = ("leading", "biased", "unbiased", "stratified")


def archive():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        tmp = RAW.with_suffix(".part")
        with requests.get(URL, stream=True, timeout=(30, 120)) as r, tmp.open(
            "wb"
        ) as f:
            r.raise_for_status()
            for chunk in r.iter_content(2**20):
                f.write(chunk)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA:
            raise ValueError("Unexpected source archive")
        tmp.replace(RAW)
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA:
        raise ValueError("Source archive differs from lock")
    return zipfile.ZipFile(RAW)


def options(spec, j, law):
    p, x = law
    if len(x) == 1:
        x = np.repeat(x, 2, axis=0)
        p = np.array([1.0, 0.0])
    upper = x[0] @ np.diag(j)
    center = x[1] @ np.diag(j)
    cross = np.sqrt(x[1].prod()) * (j[0, 1] + j[1, 0])
    return [float(p[0]), upper / 3, (center - cross) / 3, (center + cross) / 3]


def data(subjects):
    fit_sha = hashlib.sha256(FIT.read_bytes()).hexdigest()
    if fit_sha != "51d66cf82c068ce20a21646f6bc1faf157fb7ad4723c6ec78aa918c6702abb9b":
        raise ValueError("Forecast lock differs")
    model = json.loads(FIT.read_text())
    rows = []
    coverage = []
    with archive() as z:
        for sub in sorted(subjects):
            for act in range(1, 13):
                for trial in range(1, 6):
                    name = f"USC-HAD/Subject{sub}/a{act}t{trial}.mat"
                    payload = z.read(name)
                    a = loadmat(
                        io.BytesIO(payload), variable_names=["sensor_readings"]
                    )["sensor_readings"][::2, :3]
                    clips = a[: len(a) // 64 * 64].reshape(-1, 64, 3)
                    ok = np.isfinite(clips[:, :32]).all((1, 2)) & np.isfinite(
                        clips[:, [35, 47]]
                    ).all((1, 2))
                    coverage.append(
                        dict(
                            subject=sub,
                            activity=act,
                            trial=trial,
                            sha256=hashlib.sha256(payload).hexdigest(),
                            half_rate_samples=len(a),
                            complete=len(clips),
                            valid=int(ok.sum()),
                        )
                    )
                    clips = clips[ok]
                    if not len(clips):
                        continue
                    last = clips[:, 31, None]
                    x = np.column_stack(
                        ((clips[:, 16:32] - last).reshape(len(clips), -1), last[:, 0])
                    )
                    d = predict(x, model)
                    r = clips[:, [35, 47]] - last - 0.5 * d
                    u, s, vh = np.linalg.svd(d, full_matrices=False)
                    j = u.transpose(0, 2, 1) @ r @ vh.transpose(0, 2, 1)
                    ref = ((r + 0.5 * d) ** 2 - (r - 0.5 * d) ** 2).mean((1, 2))
                    for i, start in enumerate(64 * np.flatnonzero(ok)):
                        row = dict(
                            subject=sub,
                            activity=act,
                            trial=trial,
                            start=start,
                            gap=ref[i],
                            leading=s[i, 0] * j[i, 0, 0] / 3,
                        )
                        for rule, law in (
                            ("biased", rank_two_biased(s[i])[1]),
                            ("unbiased", lifted(s[i])),
                        ):
                            row.update(
                                zip(
                                    (rule + c for c in ("_p", "_a", "_b", "_c")),
                                    options(s[i], j[i], law),
                                )
                            )
                        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def moments(g, rule):
    gap = g.gap.to_numpy()
    if rule == "leading":
        bias = g.leading.to_numpy() - gap
        return bias, np.zeros_like(bias)
    p0 = g[rule + "_p"].to_numpy()
    probs = np.column_stack((p0, (1 - p0) / 2, (1 - p0) / 2))
    e = g[[rule + "_" + c for c in "abc"]].to_numpy() - gap[:, None]
    bias = (probs * e).sum(1)
    return bias, (probs * (e - bias[:, None]) ** 2).sum(1)


def coefficients(g):
    rules = {}
    for rule in RULES[:-1]:
        b, v = moments(g, rule)
        rules[rule] = [float(np.mean(v + b * b)), float(b.mean() ** 2)]
    gap = g.gap.to_numpy()
    triple = gap[: len(gap) // 3 * 3].reshape(-1, 3)
    rules["stratified"] = [float(3 * np.var(triple, axis=1).mean()), 0.0]
    return rules


def fit():
    df, coverage = data(CAL)
    activities = {}
    for act, g in df.groupby("activity"):
        sets = [coefficients(d) for _, d in g.groupby("subject")]
        activities[str(act)] = dict(
            fixed_ridge=bool(g.groupby("subject").gap.mean().mean() > 0),
            rules={r: np.mean([c[r] for c in sets], axis=0).tolist() for r in RULES},
        )
    seal(
        LOCK,
        dict(
            source=SHA,
            forecast=hashlib.sha256(FIT.read_bytes()).hexdigest(),
            calibration=sorted(CAL),
            activities=activities,
            windows=len(df),
        ),
    )
    coverage.to_csv(OUT / "panel_calibration_sources.csv", index=False)


def test():
    lock = json.loads(LOCK.read_text())
    if lock["calibration"] != sorted(CAL) or lock["source"] != SHA:
        raise ValueError("Calibration lock mismatch")
    df, coverage = data(set(range(1, 15)) - CAL)
    df.to_csv(
        OUT / "panel_windows.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    coverage.to_csv(OUT / "panel_test_sources.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fit", "test"))
    {"fit": fit, "test": test}[p.parse_args().stage]()
