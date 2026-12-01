"""Prospective forecast choice using early native measurements from one Cook Inlet day."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from acoustic_audit import LEADS, OUT, all_outcomes, native_minimax, seal
from channel_spectrum import finite_atoms, lifted

RAW = Path("data/packet_value/cook_inlet/THEOM_DEPLOY.2021-07-02.nc")
SOURCE_HASH = "438030b21cd4fc24bfa25e07fd0ae6f9c7f5ea0015eec3fadd0fdd7f3efcc2cb"
HOUR = 4 * 3600
FIT = OUT / "cook_fit.json"
SCOUT = OUT / "cook_scout.json"
RULES = ("native", "sparse_times", "full", "lifted", "balanced")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Record:
    def __init__(self, file):
        if file.attrs["coord_sys"] != b"beam" or int(file.attrs["fs"].item()) != 4:
            raise ValueError("Expected the native 4 Hz Signature500 record")
        self.beams = file["vel"]
        self.clock = file["time"]
        self.cell = int(np.flatnonzero(file["range"][:] >= 5.)[0])
        transform = file["beam2inst_orientmat"][:].astype(float)
        self.w = np.vstack((transform[:2], transform[2:].mean(axis=0)))
        self.q = np.linalg.pinv(self.w)

    def windows(self, start, count):
        """Read only this requested stretch, including its eight-sample prefixes."""
        stop = start + 32 * count
        raw = self.beams[:, self.cell, start:stop].T.astype(float).reshape(count, 32, 4)
        clock = self.clock[start:stop].reshape(count, 32)
        finite = np.isfinite(raw[:, :8]).all(axis=(1, 2)) & np.isfinite(raw[:, 7 + LEADS]).all(axis=(1, 2))
        regular = (np.abs(np.diff(clock, axis=1) - 250000) <= 10000).all(axis=1)
        raw = raw[finite & regular]
        prefix = raw[:, :8] @ self.w.T
        last = prefix[:, -1]
        x = np.column_stack(((prefix - last[:, None]).reshape(len(raw), 24), last))
        return x, last, raw[:, 7 + LEADS]


def contrasts(x, model):
    z = (x - model["mean"]) / model["scale"]
    return (z @ model["coef"] + model["intercept"]).reshape(-1, len(LEADS), 3)


def losses(last, beams, d, w):
    error = beams @ w.T - last[:, None]
    return np.mean(error**2, axis=(1, 2)), np.mean((error - d)**2, axis=(1, 2))


def fit(record):
    x, last, beams = record.windows(0, 6 * HOUR // 32)
    y = (beams @ record.w.T - last[:, None]).reshape(len(x), -1)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.
    z = (x - x.mean(axis=0)) / scale
    intercept = y.mean(axis=0)
    coef = np.linalg.solve(z.T @ z + .001 * len(x) * np.eye(z.shape[1]), z.T @ (y - intercept))
    model = dict(mean=x.mean(axis=0).tolist(), scale=scale.tolist(), coef=coef.tolist(),
                 intercept=intercept.tolist(), training=len(x), source_sha256=SOURCE_HASH)
    x, last, beams = record.windows(6 * HOUR, 2 * HOUR // 32)
    lp, lr = losses(last, beams, contrasts(x, model), record.w)
    model.update(pilot=len(x), pilot_persistence=float(lp.mean()), pilot_ridge=float(lr.mean()),
                 fixed_ridge=bool(lr.mean() < lp.mean()))
    seal(FIT, model)


def distributions(record, last, beams, d):
    midpoint = last + .5 * d
    raw_residual = beams - midpoint @ record.q.T
    coef = d @ record.w
    p = native_minimax(np.linalg.norm(coef, axis=0))
    rules = {"native": all_outcomes(raw_residual, coef, p),
             "sparse_times": all_outcomes(raw_residual, coef, None)}
    field_residual = beams @ record.w.T - midpoint
    full = float(2 * np.mean(d * field_residual))
    rules["full"] = (np.ones(1), np.array([full]))
    u, s, vh = np.linalg.svd(d, full_matrices=False)
    rotated = u.T @ field_residual @ vh.T
    for name, law in (("lifted", lifted(s)), ("balanced", (np.ones(1), s[None]))):
        p, atoms = finite_atoms(*law)
        rules[name] = p, (2 / d.size) * np.einsum("kij,ij->k", atoms, rotated)
    for p, values in rules.values():
        np.testing.assert_allclose(p @ values, full, rtol=1e-10, atol=1e-12)
    return rules, full, bool(s[2] <= .5 * s[1])


def scout(record):
    model = json.loads(FIT.read_text())
    blocks = []
    for start in range(8 * HOUR, 24 * HOUR, 2400):
        x, last, beams = record.windows(start, 2)
        if len(x) != 2:
            continue
        d = contrasts(x, model)
        audits = [distributions(record, l, b, delta) for l, b, delta in zip(last, beams, d)]
        block = dict(start=start, certified=sum(a[2] for a in audits), p_ridge={}, audit_mse={})
        for name in RULES:
            (pa, va), (pb, vb) = (a[0][name] for a in audits)
            block["p_ridge"][name] = float(pa @ ((va[:, None] + vb) > 0) @ pb)
            block["audit_mse"][name] = float(.5 * (pa @ (va - audits[0][1])**2 + pb @ (vb - audits[1][1])**2))
        blocks.append(block)
    seal(SCOUT, dict(fit_sha256=sha(FIT), scheduled=96, blocks=blocks))


def future(record):
    model = json.loads(FIT.read_text())
    earlier = json.loads(SCOUT.read_text())
    if earlier["fit_sha256"] != sha(FIT):
        raise ValueError("Forecast parameters differ from the scout lock")
    rows = []
    for block in earlier["blocks"]:
        x, last, beams = record.windows(block["start"] + 1200, 2)
        if len(x) != 2:
            continue
        lp, lr = (float(v.mean()) for v in losses(last, beams, contrasts(x, model), record.w))
        row = dict(start=block["start"], stratum=(block["start"] // HOUR - 8) // 4,
                   persistence=lp, ridge=lr, oracle=min(lp, lr), fixed=lr if model["fixed_ridge"] else lp,
                   certified=block["certified"])
        for name, p in block["p_ridge"].items():
            row[name] = p * lr + (1 - p) * lp
            row[f"audit_mse_{name}"] = block["audit_mse"][name]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "cook_blocks.csv", index=False)


def stats():
    df = pd.read_csv(OUT / "cook_blocks.csv")
    rows = []
    for group, frame in [("all", df), *df.groupby("stratum")]:
        for name in (*RULES, "fixed", "persistence", "ridge", "oracle"):
            loss = frame[name].mean()
            rows.append(dict(stratum=group, design=name, blocks=len(frame), future_mse=loss,
                             relative_to_fixed=loss / frame["fixed"].mean(),
                             early_score_rmse=np.sqrt(frame[f"audit_mse_{name}"].mean()) if name in RULES else None))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "cook_summary.csv", index=False)
    print(result[result.stratum == "all"].to_string(index=False))
    print("Half threshold:", df.certified.sum(), "/", 2 * len(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "scout", "future", "stats"))
    args = parser.parse_args()
    if args.stage == "stats":
        stats()
    else:
        if sha(RAW) != SOURCE_HASH:
            raise ValueError("Source does not match the published record used here")
        with h5py.File(RAW, rdcc_nbytes=64 * 2**20) as source:
            {"fit": fit, "scout": scout, "future": future}[args.stage](Record(source))
