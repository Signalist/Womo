"""Evaluate a prescribed rank-two readout against stationary measured noise differences."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from directional_noise import (atom_moments, geometry, physical_settings,
                               preconditioned_settings, two_settings)
from miluv_noise_source import DATA, SECOND_NS


OUT = Path("results/icml")
LOCK = Path("configs/icml/miluv_noise_lock.json")
ARTIFACT = OUT / "miluv_directional_noise_pairs.csv.gz"
CONTRAST = np.array([[1, 0, 0], [0, 0.5 / np.sqrt(2), 0.5 / np.sqrt(2)]])
BASELINES = ("residual", "noise")
DESIGNS = ("combined", *BASELINES, "two_settings")


def pair_data(path, start):
    with np.load(path) as d:
        clock = d["ts"]
        vectors = d["xyz"]
    clock = clock - clock[0]
    order = np.argsort(clock, kind="stable")
    clock = clock[order]
    last = np.r_[clock[1:] != clock[:-1], True]
    clock, vectors = clock[last], vectors[order[last]]
    if clock[-1] < (start + 599.60) * SECOND_NS:
        raise ValueError(f"Compressed prefix does not reach the frozen time split: {path}")
    seconds = np.arange(start, start + 600)
    targets = seconds[:, None] * SECOND_NS + [100_000_000, 600_000_000]
    end = np.searchsorted(clock, targets, side="right") - 1
    delay = targets - clock[end]
    steps = clock[end] - clock[end-1]
    good = np.all((end > 0) & (delay >= 0) & (delay <= 20_000_000)
                  & (steps >= 1_000_000) & (steps <= 20_000_000), axis=1)
    end = end[good]
    return seconds[good], (vectors[end] - vectors[end-1]) / np.sqrt(2)


def designs(covariance, radius):
    left, scales, right, variances, basis = geometry(CONTRAST, covariance)
    ratio = np.sqrt((radius ** 2 + variances[1]) / (radius ** 2 + variances[0]))
    return {
        "combined": physical_settings(CONTRAST, covariance, radius),
        "residual": preconditioned_settings(CONTRAST, right, basis, np.ones(2)),
        "noise": physical_settings(CONTRAST, covariance, 0),
        "two_settings": two_settings(left, scales, right, basis, ratio),
    }


def topic_paths(sources):
    for record in sources:
        for kind in record["topics"]:
            yield f'{record["device"]}-{kind}'


def pilot():
    sources = json.loads((DATA / "sources.json").read_text())
    lock = {"sources": sources, "devices": {}}
    for device in topic_paths(sources):
        _, errors = pair_data(DATA / f"{device}.npz", 120)
        covariance = np.cov(errors.reshape(-1, 3), rowvar=False, ddof=0)
        radius = np.sqrt(np.trace(covariance) / 3)
        modeled = {}
        for name, atoms in designs(covariance, radius).items():
            t, noise, _ = atom_moments(*atoms, CONTRAST, covariance)
            modeled[name] = radius ** 2 * t + noise
        lock["devices"][device] = {
            "covariance": covariance.tolist(), "pilot_pairs": len(errors),
            "radius_squared": radius ** 2, "modeled_mixed_risk": modeled,
            "primary_baseline": min(BASELINES, key=modeled.__getitem__),
        }
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    print("Pilot controls frozen for", len(lock["devices"]), "native instruments")


def test():
    lock = json.loads(LOCK.read_text())
    stored = json.loads((DATA / "sources.json").read_text())
    if stored != lock["sources"]:
        raise ValueError("Publisher prefixes do not match the fit lock")
    losses = []
    diagnostics = {}
    for device, fitted in lock["devices"].items():
        seconds, errors = pair_data(DATA / f"{device}.npz", 780)
        C = np.asarray(fitted["covariance"])
        radius = np.sqrt(fitted["radius_squared"])
        table = pd.DataFrame({"device": device, "second": seconds})
        flattened = errors.reshape(len(errors), -1)
        second_moment = flattened.T @ flattened / len(errors)
        maximal_discrepancy = 0
        for name, atoms in designs(C, radius).items():
            probabilities, directions, decoders = atoms
            t, _, _ = atom_moments(*atoms, CONTRAST, C)
            projected = errors @ directions.T
            noise = np.sum(projected * decoders.T[None], axis=1)
            estimate = noise ** 2 @ probabilities
            expanded = (decoders[:, :, None] * directions[:, None, :]).reshape(len(probabilities), -1)
            independent = probabilities @ np.diag(expanded @ second_moment @ expanded.T)
            discrepancy = abs(estimate.mean() - independent)
            assert discrepancy <= 2e-13 * independent
            maximal_discrepancy = max(maximal_discrepancy, discrepancy)
            table[name] = t * radius ** 2 + estimate
        p = second_moment[:3, :3]
        q = second_moment[3:, 3:]
        diagnostics[device] = {
            "test_pairs": len(errors),
            "normalized_temporal_cross_covariance": float(
                np.linalg.norm(second_moment[:3, 3:]) / np.sqrt(np.linalg.norm(p) * np.linalg.norm(q))
            ),
            "max_noise_expectation_discrepancy": maximal_discrepancy,
        }
        losses.append(table)
    (OUT / "miluv_directional_noise_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    frame = pd.concat(losses, ignore_index=True)
    frame.to_csv(ARTIFACT, index=False, compression={"method": "gzip", "mtime": 0})
    stats(frame)


def stats(frame):
    lock = json.loads(LOCK.read_text())
    diagnostics = json.loads((OUT / "miluv_directional_noise_diagnostics.json").read_text())
    devices = {}
    rng = np.random.default_rng(91652)
    for device, data in frame.groupby("device", sort=True):
        fitted = lock["devices"][device]
        baseline = fitted["primary_baseline"]
        modeled = fitted["modeled_mixed_risk"]
        _, _, _, variances, _ = geometry(CONTRAST, np.array(fitted["covariance"]))
        mean = data[list(DESIGNS)].mean()
        complete = []
        for _, block in data.groupby(data["second"] // 30):
            if len(block) == 30:
                complete.append(block[["combined", baseline]].mean().to_numpy())
        if not complete:
            raise ValueError(f"No complete bootstrap blocks: {device}")
        ids = rng.integers(len(complete), size=(20_000, len(complete)))
        draws = np.asarray(complete)[ids].mean(axis=1)
        interval = np.quantile(draws[:, 0]/draws[:, 1], (0.025, 0.975))
        devices[device] = {
            "pilot_pairs": fitted["pilot_pairs"],
            "test_pairs": len(data), "complete_30_second_blocks": len(complete),
            "projected_pilot_noise_variance_ratio": float(variances[1] / variances[0]),
            "locked_comparator": baseline,
            "pilot_modeled_mixed_risk_ratio": modeled["combined"] / modeled[baseline],
            "test_mixed_risk_by_rule": mean.to_dict(),
            "test_primary_ratio": mean["combined"] / mean[baseline],
            "test_primary_ratio_descriptive_interval": interval.tolist(),
            **diagnostics[device],
        }
    result = {
        "devices": devices,
        "median_primary_test_ratio": float(np.median([row["test_primary_ratio"] for row in devices.values()])),
        "number_below_locked_endpoint": sum(bool(row["test_primary_ratio"] < 1) for row in devices.values()),
    }
    (OUT / "miluv_directional_noise.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "test", "stats"))
    args = parser.parse_args()
    if args.phase == "pilot":
        pilot()
    elif args.phase == "test":
        test()
    else:
        stats(pd.read_csv(ARTIFACT, float_precision="round_trip"))


if __name__ == "__main__":
    main()
