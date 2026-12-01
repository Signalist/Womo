"""Check the field decisions from the published beams using a separate ridge fit and score calculation."""
import hashlib
import itertools
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path("results/icml")
FILE = Path("data/packet_value/cook_inlet/THEOM_DEPLOY.2021-07-02.nc")
HORIZONS = [1, 2, 4, 8, 12, 16, 20, 24]


def features(prefix):
    return np.r_[(prefix - prefix[-1]).ravel(), prefix[-1]]


def native_weights(coefficients):
    energy = np.sum(coefficients**2, axis=0)
    heavy = np.argmax(energy)
    if 2 * energy[heavy] <= energy.sum():
        return energy / energy.sum()
    other = np.arange(4) != heavy
    ratio = np.sqrt(energy[heavy] / energy[other].sum())
    p = np.empty(4)
    p[heavy] = ratio / (1 + ratio)
    p[other] = energy[other] / energy[other].sum() / (1 + ratio)
    return p


def main():
    blocks = pd.read_csv(ROOT / "cook_blocks.csv").set_index("start")
    sealed = json.loads((ROOT / "cook_scout.json").read_text())["blocks"]
    rows = {entry["start"]: entry for entry in sealed}
    with h5py.File(FILE) as f:
        B = f["vel"][:, 4, :].T.astype(float)
        np.testing.assert_equal(f["range"][4], 5.5)
        transform = f["beam2inst_orientmat"][:].astype(float)
    four = B @ transform.T
    field = np.column_stack((four[:, :2], .5 * (four[:, 2] + four[:, 3])))
    W = np.vstack([transform[0], transform[1], (transform[2] + transform[3]) / 2])
    x, y = [], []
    for i in range(0, 86400, 32):
        x.append(features(field[i:i + 8]))
        y.append((field[i + 7 + np.array(HORIZONS)] - field[i + 7]).ravel())
    x, y = np.asarray(x), np.asarray(y)
    mean, scale, intercept = x.mean(0), x.std(0), y.mean(0)
    scale[scale < 1e-12] = 1
    a = np.vstack(((x - mean) / scale, np.sqrt(.001 * len(x)) * np.eye(x.shape[1])))
    b = np.vstack((y - intercept, np.zeros((x.shape[1], y.shape[1]))))
    weights = np.linalg.lstsq(a, b, rcond=None)[0]

    def forecasts(start):
        persistence = field[start + 7]
        change = (((features(field[start:start + 8]) - mean) / scale) @ weights + intercept).reshape(8, 3)
        ix = start + 7 + np.array(HORIZONS)
        return persistence, persistence + change, field[ix], B[ix]

    errors = []
    for start, row in blocks.iterrows():
        samples = {"native": [], "sparse_times": [], "full": []}
        for i in (start, start + 32):
            f, g, y, raw = forecasts(i)
            d, target = g - f, .5 * (g + f)
            p = native_weights(d @ W)
            residual = raw - np.linalg.lstsq(W, target.T, rcond=None)[0].T
            channel = (residual * (d @ W)).sum(0) / (12 * p)
            per_lead = (((y - f)**2 - (y - g)**2).mean(1))
            temporal = [(.5 * (u + v), 1 / 16) for u, v in itertools.product(per_lead[:4], per_lead[4:])]
            samples["native"].append(list(zip(channel, p)))
            samples["sparse_times"].append(temporal)
            samples["full"].append([(per_lead.mean(), 1.)])
        loss = []
        for i in (start + 1200, start + 1232):
            f, g, y, _ = forecasts(i)
            loss.append([np.mean((y - f)**2), np.mean((y - g)**2)])
        lp, lr = np.mean(loss, axis=0)
        errors.extend((abs(lp - row.persistence), abs(lr - row.ridge)))
        for name, (one, two) in samples.items():
            prob = sum(p * q for (a, p), (b, q) in itertools.product(one, two) if a + b > 0)
            errors.extend((abs(prob - rows[start]["p_ridge"][name]), abs(prob * lr + (1 - prob) * lp - row[name])))
    if len(rows) != len(blocks) or max(errors) > 1e-10:
        raise ValueError(f"Field verification differs; {len(blocks)} blocks, max error {max(errors)}")
    with FILE.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    report = dict(source_sha256=digest, blocks=len(blocks), compared_values=len(errors),
                  maximum_absolute_difference=max(errors), checked_designs=list(samples))
    (ROOT / "cook_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
