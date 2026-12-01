"""Prospective native coupling comparison across physical twins of a sensor array."""

import argparse
from io import TextIOWrapper
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from hydraulic_guard import digest, write
from joint_decode_data import Record
from joint_decode_experiment import calibrate, regressor
from native_noise_study import score


URL = "https://archive.ics.uci.edu/static/public/361/twin%2Bgas%2Bsensor%2Barrays.zip"
ARCHIVE = Path("data/packet_value/twin_native_noise/twin.zip")
PROTOCOL = Path("configs/icml/twin_native_noise.md")
SEAL = PROTOCOL.with_suffix(".json")
FIT = PROTOCOL.with_name("twin_native_noise_fit.json")
TABLE = Path("results/icml/twin_native_noise_runs.csv")
SUMMARY = Path("results/icml/twin_native_noise.json")
OFFSETS = (0, 30, 60, 90, 120, 150, 250, 350, 450, 550, 650, 750)
MEMBER = re.compile(r"B([1-5])_G(Ea|CO|Ey|Me)_F(\d{3})_R(\d+)\.txt", re.I)


def signature():
    modules = ("twin_native_noise", "native_noise_study", "native_minimax", "spectral_guard", "joint_decode",
               "joint_decode_experiment")
    paths = [PROTOCOL, *(Path("src")/f"{name}.py" for name in modules)]
    return {"archive_url": URL, "sha256": {str(path): digest(path) for path in paths}}


def ensure_sealed():
    if json.loads(SEAL.read_text()) != signature():
        raise ValueError("Prespecified source or score code changed")


def members(archive):
    records = {}
    for entry in archive.namelist():
        if (m := MEMBER.fullmatch(Path(entry).name)):
            board, gas, concentration, repetition = m.groups()
            key = int(board), f"{gas}-{concentration}", int(repetition)
            if key in records:
                raise ValueError(f"Duplicate measurement {key}")
            records[key] = entry
    expected = {1: 160, 2: 160, 3: 160, 4: 80, 5: 80}
    if {b: sum(k[0] == b for k in records) for b in expected} != expected:
        raise ValueError("The physical board census differs from the archive documentation")
    return records


def series(archive, name):
    rows = []
    count = 0
    window = []
    with TextIOWrapper(archive.open(name), encoding="ascii") as stream:
        for line in stream:
            if not line.strip():
                continue
            fields = line.replace(",", " ").split() if count == 0 else None
            if count == 0 and (not fields or fields[0].lower() in ("time", "timestamp", "time(s)")):
                continue
            offset = count % 2000
            count += 1
            if offset not in OFFSETS:
                continue
            values = np.asarray([float(x) for x in line.replace(",", " ").split()])
            if values.shape != (9,):
                raise ValueError(f"Unexpected native time-series width in {name}")
            window.append(values[[0,1,2,3,5,6,7]])
            if offset == OFFSETS[-1]:
                rows.append(np.array(window))
                window = []
    if count < 58_000 or not rows:
        raise ValueError(f"The cycle count in {name} is incompatible with the source schema")
    raw = np.stack(rows)
    keep = np.isfinite(raw).all(axis=(1,2)) & (np.diff(raw[:, :, 0], axis=1) > 0).all(axis=1)
    if not keep.any():
        raise ValueError(f"No valid complete windows in {name}")
    return raw[keep, :, 1:], float(np.median(np.diff(raw[keep, :6, 0], axis=1))/30)


def example(values):
    prefix = values[:, 5]
    x = np.column_stack((prefix, (values[:, :5]-prefix[:, None]).reshape(len(prefix), 30)))
    audit = np.column_stack((values[:, 6:9, :3].reshape(-1,9), values[:, 6:9, 3:].reshape(-1,9)))
    later = values[:, 9:].reshape(-1, 18)
    y = np.column_stack((audit, later))
    return Record({}, x, np.tile(prefix, (1,6)), y)


def development(archive, manifest, board):
    return [series(archive, manifest[k])[0] for k in sorted(manifest) if k[0] == board]


def fit():
    ensure_sealed()
    with ZipFile(ARCHIVE) as z:
        manifest = members(z)
        training, pilot = (development(z, manifest, board) for board in (1, 2))
    center = np.mean([raw[:, :6].mean(axis=(0,1)) for raw in training], axis=0)
    sd = np.sqrt(np.mean([((raw[:, :6]-center)**2).mean(axis=(0,1)) for raw in training], axis=0))
    if np.any(sd <= 0):
        raise ValueError("A training channel has no observed variation")
    train, cal = ([example((raw-center)/sd) for raw in subset] for subset in (training,pilot))
    model = regressor(train)
    moments = calibrate(cal, model)
    lock = {"archive_sha256": digest(ARCHIVE), "archive_bytes": ARCHIVE.stat().st_size, "signature": signature(),
            "mean": center.tolist(), "std": sd.tolist(), "model": model, "moments": moments,
            "development_runs": [len(train), len(cal)],
            "development_windows": [sum(len(x.future) for x in batch) for batch in (train,cal)]}
    write(FIT, lock)
    print("training and pilot runs", lock["development_runs"], "windows", lock["development_windows"], flush=True)


def summary(table, lock):
    per_board = table.groupby(["board","condition"])[["sse_baseline","sse_coupling"]].mean()
    means = per_board.groupby("condition").mean()
    if tuple(per_board.index.get_level_values("board").unique()) != (3,4,5):
        raise ValueError("The held-out board indices do not match the protocol")
    if len(means) != 40 or len(per_board) != 120:
        raise ValueError("The original matched operating conditions are required")
    draws = np.random.default_rng(361203).integers(len(means), size=(50_000,len(means)))
    frames = means.to_numpy()[draws].mean(axis=1)
    by_board = per_board.groupby("board").mean()
    both = means.mean()
    interval = np.quantile(np.sqrt(frames[:,1]/frames[:,0]), [.025,.975])
    board_ratios = np.sqrt(by_board.sse_coupling/by_board.sse_baseline)
    result = {"archive_sha256": lock["archive_sha256"], "heldout_runs": len(table),
              "heldout_windows": int(table.windows.sum()), "condition_count": len(means),
              "heldout_boards": [3,4,5], "audit_rmse_baseline": float(np.sqrt(both.sse_baseline)),
              "audit_rmse_coupled": float(np.sqrt(both.sse_coupling)),
              "primary_ratio": float(np.sqrt(both.sse_coupling/both.sse_baseline)),
              "primary_interval": interval.tolist(), "board_ratios": board_ratios.to_dict(),
              "conditions_improved": int((means.sse_coupling < means.sse_baseline).sum()),
              "maximum_worst_ratio": float(table.max_worst_ratio.max()),
              "maximum_white_noise_difference": float(table.max_noise_difference.max()),
              "median_seconds_per_row": float(table.seconds_per_row.median()),
              "primary_confirmed": bool(interval[1] < 1 and board_ratios.max() < 1)}
    write(SUMMARY, result)
    print(json.dumps(result, indent=2), flush=True)


def test():
    ensure_sealed()
    lock = json.loads(FIT.read_text())
    if lock["signature"] != signature() or lock["archive_sha256"] != digest(ARCHIVE):
        raise ValueError("Source or score code changed after the calibration freeze")
    rows = []
    with ZipFile(ARCHIVE) as z:
        manifest = members(z)
        for (board, condition, repeat), name in sorted(manifest.items()):
            if board <= 2:
                continue
            raw, spacing = series(z, name)
            sample = example((raw-lock["mean"])/lock["std"])
            rows.append({"board": board, "condition": condition, "repeat": repeat, "windows": len(raw),
                         "seconds_per_row": spacing, **score(sample, lock["model"], lock["moments"])})
    table = pd.DataFrame(rows)
    table.to_csv(TABLE, index=False)
    summary(table, lock)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "fit", "test", "stats"))
    stage = p.parse_args().stage
    if stage == "seal":
        assert not any(p.exists() for p in (ARCHIVE,FIT))
        write(SEAL, signature(), "x")
    elif stage == "fit":
        fit()
    elif stage == "test":
        test()
    else:
        summary(pd.read_csv(TABLE, float_precision="round_trip"), json.loads(FIT.read_text()))
