"""Check the held-out sensor-array score from a second raw-data parser."""

from collections import Counter
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from native_minimax import noise_neutral_coupling
from twin_native_noise import ARCHIVE, FIT, TABLE, members


OUT = Path("results/icml/twin_native_noise_replay.json")


def read(z, name):
    with TextIOWrapper(z.open(name), encoding="ascii") as stream:
        data = pd.read_csv(stream, sep=r"[\s,]+", engine="python", header=None, dtype=str)
    if data.iloc[0,0].lower() in ("time", "timestamp", "time(s)"):
        data = data.iloc[1:]
    raw = data.to_numpy(dtype=float)
    offsets = np.array([0,30,60,90,120,150,250,350,450,550,650,750])
    ticks = np.rint(raw[:,0]*100).astype(int)
    count = Counter(ticks)
    row = {k: i for i,k in enumerate(ticks) if count[k] == 1}
    schedule = np.arange(0, 60_000, 2000)[:,None]+offsets
    valid = [[row[k] for k in window] for window in schedule if all(k in row for k in window)]
    values = raw[valid][:, :, (1,2,3,5,6,7)]
    return values[np.isfinite(values).all(axis=(1,2))]


def recheck(raw, lock):
    known = (raw-lock["mean"])/lock["std"]
    model = lock["model"]
    covariance = np.array(lock["moments"]["covariance"])[:18, :18]
    center = np.array(lock["moments"]["center"])[:18]
    slopes = np.array(model["slope"])[:, :18]
    intercept = np.array(model["intercept"])[:18]
    masks = [np.r_[np.arange(a,9,3),np.arange(9+b,18,3)] for a in range(3) for b in range(3)]
    m = np.zeros((9,18))
    for k, ids in enumerate(masks):
        m[k,ids] = 1.
    losses, checks = [], []
    for record in known:
        prefix = record[5]
        feature = np.r_[prefix, *(row-prefix for row in record[:5])]
        base = np.r_[np.tile(prefix[:3], 3), np.tile(prefix[3:], 3)]
        ridge = base + intercept + ((feature-model["feature_mean"])/model["feature_std"])@slopes
        truth = np.r_[record[6:9,:3].ravel(),record[6:9,3:].ravel()]
        a = ridge + center
        d = (ridge-base)/9
        gap = np.mean((truth-base)**2-(truth-ridge)**2)
        anchor = np.mean((a-base)**2-(a-ridge)**2)
        marginals = []
        for group in (masks[0][:3], masks[0][3:]):
            axes = [group+i for i in range(3)]
            u = np.array([np.sqrt(d[j]@covariance[np.ix_(j,j)]@d[j]) for j in axes])
            marginals.append(.99*u/u.sum()+.01/3 if u.sum()>0 else np.full(3, 1/3))
        p = np.outer(*marginals).ravel()
        q = noise_neutral_coupling(d, p, covariance)
        w = m*(d/(p@m))
        effects = w-d
        estimated = anchor + w@(truth-a)
        error = estimated-gap
        losses.append([p@(error**2), q@(error**2)])
        variance = [np.linalg.norm(effects.T*np.sqrt(law), ord=2)**2 for law in (p,q)]
        noise = (q-p)@(w**2).sum(axis=1)
        checks.append([abs(q@estimated-gap), variance[1]/variance[0] if variance[0]>0 else 1., abs(noise)])
    return np.mean(losses, axis=0), np.max(checks, axis=0)


def run():
    lock = json.loads(FIT.read_text())
    table = pd.read_csv(TABLE).set_index(["board","condition","repeat"])
    results = []
    with ZipFile(ARCHIVE) as z:
        manifest = members(z)
        keys = [min(k for k in manifest if k[0] == b and table.loc[k].windows > 0) for b in (3,5)]
        for key in keys:
            raw = read(z, manifest[key])
            scores, checks = recheck(raw, lock)
            reference = table.loc[key]
            target = reference[["sse_baseline","sse_coupling"]].to_numpy(dtype=float)
            np.testing.assert_allclose(scores, target, rtol=1e-9, atol=1e-13)
            assert len(raw) == reference.windows and checks[0] < 1e-11 and checks[1] <= 1+5e-10 and checks[2]<1e-11
            results.append({"run": Path(manifest[key]).name, "windows": len(raw),
                            "max_run_mse_difference": float(np.max(np.abs(scores-target))),
                            "max_score_bias": float(checks[0]), "max_variance_ratio": float(checks[1]),
                            "max_white_noise_difference": float(checks[2])})
    payload = json.dumps(results, indent=2) + "\n"
    OUT.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    run()
