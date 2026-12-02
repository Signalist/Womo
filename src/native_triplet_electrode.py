"""Use the frozen pairwise-matched selection rule on new ScioSpec radii."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from native_sciospec import forecast, read_member, residual_moment
from native_sciospec_source import LOCK, ROOT, fetch_full, fetch_member
from native_triplet import evaluate

REGISTERED = Path("configs/icml/native_triplet_electrode.json")
OUT = Path("results/icml")
ROWS = OUT / "native_triplet_electrode_files.csv"
SUMMARY = OUT / "native_triplet_electrode.json"


def summaries(rows):
    eligible = [row for row in rows if int(row["complete_windows"])]
    fields = ("product", "triplet", "oracle", "conditional_product", "prefix_only",
              "mse_product", "mse_triplet", "mistake_product", "mistake_triplet",
              "pilot_regret_product", "pilot_regret_triplet")
    diameters = sorted({int(row["diameter_mm"]) for row in eligible})
    clusters = [np.asarray([[float(row[key]) for key in fields] for row in eligible
                            if int(row["diameter_mm"]) == cylinder]) for cylinder in diameters]
    average = np.mean([c.mean(axis=0) for c in clusters], axis=0)
    ratio = average[1]/average[0]
    rng = np.random.default_rng(49524)
    sampled = np.mean([c[rng.integers(len(c), size=(50000, len(c)))].mean(axis=1) for c in clusters], axis=0)
    interval = np.quantile(sampled[:, 1]/sampled[:, 0], [.025, .975])
    result = {
        "scheduled_radius_files":len(rows), "eligible_radius_files":len(eligible),
        "windows":sum(int(row["complete_windows"]) for row in eligible),
        "heldout_objects":diameters, "regret_ratio":float(ratio),
        "paired_radius_cluster_interval":interval.tolist(),
        "primary_criterion_met":bool(len(eligible) >= 6 and interval[-1] < 1. and ratio <= .98),
        "object_ratios":{str(diameter):float(c[:,1].mean()/c[:,0].mean()) for diameter,c in zip(diameters, clusters)},
        "pooled":dict(zip(fields, average.tolist())),
        "reference_wins":[sum(int(row[f"winner_{i}"]) for row in eligible) for i in range(3)],
        "radius_files_improved":sum(float(row["triplet"]) < float(row["product"]) for row in eligible),
        "numerical_checks":{key:max(float(row[key]) for row in eligible) for key in eligible[0] if key.startswith("max_")},
    }
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    SUMMARY.write_text(payload)
    print(payload, end="")


def test(full_archive):
    prior = json.loads(LOCK.read_text())
    trial = json.loads(REGISTERED.read_text())
    if trial["archive"] != prior["archive"]:
        raise ValueError("The electrode locks describe different archives.")
    cal = [m for m in prior["members"] if m["role"] == "pilot"]
    ROOT.mkdir(parents=True, exist_ok=True)
    members = cal + trial["members"]
    if full_archive:
        fetch_full(trial["archive"], members)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda member: fetch_member(trial["archive"], member), members))

    cal_data = [read_member(member)[0] for member in cal]
    moment = np.mean([residual_moment(data, "steady") for data in cal_data], axis=0)
    scale = np.sqrt(moment.trace()/len(moment))
    moment /= scale**2
    prefix = np.concatenate([data[:, 1:4].reshape(-1, 9)/scale for data in cal_data])
    deviation = prefix.std(axis=0)
    residuals = np.concatenate([data[:, 4:].reshape(-1, 18)/scale - forecast(data, scale, "steady")[1]
                                for data in cal_data])
    pilot = (prefix/deviation, deviation, residuals)
    rows = []
    for member in trial["members"]:
        data, metadata = read_member(member)
        issued, anchor = forecast(data, scale, "steady")
        features = data[:, 1:4].reshape(-1, 9)/scale
        target = data[:, 4:].reshape(-1, 18)/scale
        rows.append(dict(**metadata, **evaluate(features, issued, anchor, target, moment, pilot)))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with ROWS.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summaries(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "stats"))
    parser.add_argument("--full-archive", action="store_true")
    args = parser.parse_args()
    if args.mode == "test":
        test(args.full_archive)
    else:
        with ROWS.open() as stream:
            summaries(list(csv.DictReader(stream)))
