"""Calibrate an exact whole-participant regret budget for sparse verification."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from native_chrono import record_scores
from native_stop import ERR_TOL, confidence_and_error, estimates, path, split_rank
from native_wisdm import fit, forecasts, graph


CONFIG = Path("configs/icml/native_regret.json")
CACHE = Path("cache/icml/native_regret")
RESULT = Path("results/icml/native_regret.json")
ORDERS = ("chronological", "buffered")
CALIBRATED = ("exact", "separable", "fixed_count", "exact_winner")
POLICIES = (*CALIBRATED, "full", "no_read")


def source(cfg):
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, expected in cfg["publisher_sha256"].items():
        file = CACHE / name
        if not file.exists():
            staged = file.with_suffix(file.suffix + ".part")
            with urlopen(cfg["publisher_url"] + name, timeout=45) as reply, staged.open("wb") as out:
                shutil.copyfileobj(reply, out)
            with staged.open("rb") as inp:
                assert hashlib.file_digest(inp, "sha256").hexdigest() == expected, name
            staged.replace(file)
        with file.open("rb") as inp:
            assert hashlib.file_digest(inp, "sha256").hexdigest() == expected, name
    return CACHE / "data.zip", CACHE / "users.csv"


def participant(archive, names, cfg):
    size = cfg["window_frames"]
    windows = []
    attempted = malformed = 0
    for name in names:
        block = []
        with archive.open(name) as inp:
            for line in inp:
                attempted += 1
                try:
                    x, y, z = map(float, line.split(b","))
                    if not np.isfinite(x + y + z):
                        raise ValueError("nonfinite acceleration")
                except ValueError:
                    malformed += 1
                    block.clear()
                    continue
                block.append((x, y, z))
                if len(block) == size:
                    windows.append(block)
                    block = []
    return (np.asarray(windows, dtype=float).reshape(-1, size, 3) / cfg["counts_per_g"],
            dict(files=len(names), rows=attempted, malformed=malformed,
                 retained_rows=len(windows) * size, windows=len(windows)))


def forecast_trace(data, cfg, model, readout):
    bits, transform, _ = readout
    last = int(bits.sum())
    clock = np.r_[0, bits.cumsum()]
    issued, target = forecasts(data, cfg["prefix_frames"], model["ridge"])
    center = issued[..., -1] + model["residual_mean"]
    mse = ((issued - target[..., None]) ** 2).mean(axis=1)
    histories = {order: [] for order in ORDERS}
    root_losses = []
    for start in range(0, len(data), 64):
        take = slice(start, start + 64)
        decoded, variance = estimates(issued[take], center[take], target[take], transform)
        truth = mse[take]
        labels, confidence, regret, *_ = confidence_and_error(decoded, variance, truth, last)
        regret[:, last] = 0.
        paths = dict(chronological=np.broadcast_to(clock, (len(truth), len(clock))),
                     buffered=path(labels, variance, bits))
        for order, visits in paths.items():
            histories[order].append(tuple(np.take_along_axis(a, visits, axis=1)
                                          for a in (confidence, regret)))
        root_losses.append(truth[np.arange(len(truth)), labels[:, 0]])
    return ({order: tuple(np.concatenate(parts, axis=0) for parts in zip(*traces))
             for order, traces in histories.items()},
            mse.min(axis=1), dict(fixed=mse[:, model["fixed"]], prefix=np.concatenate(root_losses)))


def intervals(confidence):
    upper = confidence[:, :-1]
    lower = np.column_stack((np.zeros(len(upper)), np.maximum.accumulate(upper[:, :-1], axis=1)))
    return lower, upper, upper > lower


def last_exceedance(lower, upper, weights, budget):
    """Return the first threshold whose entire suffix respects the budget."""
    positive = weights > 0.
    if not positive.any():
        return 0.
    points = np.concatenate((lower[positive], upper[positive]))
    values = weights[positive]
    delta = np.concatenate((values, -values))
    perm = np.argsort(points, kind="stable")
    times, edges = np.unique(points[perm], return_index=True)
    after = np.add.reduceat(delta[perm], edges).cumsum()
    unsafe = np.flatnonzero(after[:-1] > budget)
    return float(times[unsafe[-1] + 1]) if len(unsafe) else 0.


def calibration_scores(confidence, regret, budget):
    low, high, eligible = intervals(confidence)
    weights = np.where(eligible, regret[:, :-1] / len(regret), 0.)
    future_window_maximum = np.maximum.accumulate(weights[:, ::-1], axis=1)[:, ::-1]
    exact = last_exceedance(low, high, weights, budget)
    separable = last_exceedance(low, high, np.where(eligible, future_window_maximum, 0.), budget)
    assert exact <= separable
    unsafe_steps = np.flatnonzero(regret.mean(axis=0) > budget)
    return dict(exact=exact, separable=separable,
                fixed_count=int(unsafe_steps[-1] + 1) if len(unsafe_steps) else 0,
                exact_winner=float(record_scores(confidence[:, :-1], regret[:, :-1] > ERR_TOL).max()))


def stop(confidence, regret, cutoff):
    eligible = confidence > cutoff
    eligible[:, -1] = True
    return eligible.argmax(axis=1)


def replay(confidence, regret, baseline, budget, cuts):
    zero, full = np.zeros(len(regret), dtype=int), np.full(len(regret), regret.shape[1] - 1)
    stops = {name: stop(confidence, regret, cuts[name]) for name in ("exact", "separable", "exact_winner")}
    stops.update(fixed_count=np.minimum(full, cuts["fixed_count"]).astype(int), full=full, no_read=zero)
    assert (stops["exact"] <= stops["separable"]).all()
    out = {}
    for method, reads in stops.items():
        excess = baseline if method == "no_read" else regret[np.arange(len(regret)), reads]
        out[method] = dict(frames=int(reads.sum()), mean_regret=float(excess.mean()),
                           over_budget=bool(excess.mean() > budget),
                           wrong_windows=int((excess > ERR_TOL).sum()),
                           early_windows=int((reads < full).sum()))
    return out


def summarize(cfg, people, records, cuts, reference, train_mse):
    training, calibration, testing = people
    eligible = [key for key in testing if records[key]["windows"]]
    total = sum(records[key]["windows"] for key in eligible)
    cal = sum(records[key]["windows"] for key in calibration)
    full_count = cfg["window_frames"] - cfg["prefix_frames"]
    pilot = full_count * cal
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    bootstrap = rng.integers(len(eligible), size=(cfg["bootstrap_repetitions"], len(eligible)))
    oracle_mse = np.mean([records[k]["oracle_mse"] for k in eligible])
    available = np.mean([records[k]["oracle_improvement"] for k in eligible])
    outcomes = {}
    criteria = {}
    paired = {}
    for order in ORDERS:
        method_results = {}
        reads = {}
        for method in POLICIES:
            rows = [records[k]["paths"][order][method] for k in eligible]
            means = np.array([r["frames"] / records[k]["windows"] for k, r in zip(eligible, rows)])
            reads[method] = means
            saved = full_count * total - sum(r["frames"] for r in rows)
            mean_regret = float(np.mean([r["mean_regret"] for r in rows]))
            method_results[method] = dict(
                mean_test_frames=float(means.mean()), total_test_frames=full_count * total - saved,
                test_frame_saving_ci=quantiles(1. - means[bootstrap].mean(axis=1) / full_count),
                served_fleet_saving=(1. if method == "no_read" else saved / (pilot + full_count * total)),
                extra_pilot_saving=((saved - (pilot if method in CALIBRATED else 0)) / (full_count * total)),
                test_over_budget=sum(r["over_budget"] for r in rows),
                test_wrong_windows=sum(r["wrong_windows"] for r in rows),
                test_early_windows=sum(r["early_windows"] for r in rows),
                subject_balanced_mse=float(oracle_mse + mean_regret), mean_regret=mean_regret,
                recovered_oracle_improvement=(float(1. - mean_regret / available) if available else None))
        outcomes[order] = method_results
        comparisons = {}
        for comparator in ("separable", "fixed_count"):
            experiment = reads["exact"]
            baseline = reads[comparator]
            boot_denom = baseline[bootstrap].mean(axis=1)
            ratios = np.divide(experiment[bootstrap].mean(axis=1), boot_denom,
                               out=np.ones_like(boot_denom), where=boot_denom > 0.)
            percent = 1. - experiment.mean() / baseline.mean() if baseline.mean() else 0.
            comparisons[comparator] = dict(saving=float(percent), interval=quantiles(1. - ratios))
        paired[order] = comparisons
        result = method_results["exact"]
        criteria[order] = dict(
            eligible_people=len(eligible) >= cfg["minimum_test_people"],
            observed_safety=result["test_over_budget"] / len(eligible) <= cfg["alpha"],
            fleet_saving=result["served_fleet_saving"] >= cfg["minimum_fleet_saving"],
            test_saving_ci=result["test_frame_saving_ci"][0] > 0.,
            matched_saving=all(c["saving"] >= cfg["minimum_matched_saving"] and c["interval"][0] > 0.
                               for c in comparisons.values()))
    return dict(
        participants=dict(train=training, calibration=calibration, test=testing),
        training_reference_mse=train_mse, no_read_reference=reference,
        calibration_windows=cal, test_windows=total, eligible_test_people=len(eligible),
        test_oracle_improvement=float(available),
        cutoffs={order: {k: v if np.isfinite(v) else None for k, v in cut.items()} for order, cut in cuts.items()},
        outcomes=outcomes, paired=paired, criteria=criteria,
        primary_criteria_met=all(criteria["chronological"].values()), people=records)


def quantiles(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def run(cfg):
    archive_path, registry = source(cfg)
    keys = sorted(int(row.split(",")[0]) for row in registry.read_text().splitlines())
    assert len(keys) == len(set(keys)) == 52
    permutation = np.random.default_rng(cfg["split_seed"]).permutation(keys).tolist()
    ntrain = cfg["training_people"]
    ncal = ntrain + cfg["calibration_people"]
    people = permutation[:ntrain], permutation[ntrain:ncal], permutation[ncal:]
    records = {}
    with ZipFile(archive_path) as archive:
        files = {key: [] for key in keys}
        for name in sorted(archive.namelist()):
            match = re.fullmatch(r"dataset/[^/]+_(\d+)_\d+\.csv", name)
            if match:
                files[int(match[1])].append(name)
            elif not name.endswith("/"):
                raise ValueError(f"Unexpected publisher member: {name}")
        training = []
        for key in people[0]:
            data, records[key] = participant(archive, files[key], cfg)
            if len(data):
                training.append(data)
        model = fit(training, cfg)
        readout = graph(cfg, model["moment"])
        reference_values = [forecast_trace(data, cfg, model, readout)[2] for data in training]
        train_mse = {m: float(np.mean([row[m].mean() for row in reference_values])) for m in ("fixed", "prefix")}
        reference = min(train_mse, key=train_mse.get)
        for key in people[1]:
            data, records[key] = participant(archive, files[key], cfg)
            if len(data):
                trajectories, oracle, baselines = forecast_trace(data, cfg, model, readout)
                benefit = float((baselines[reference] - oracle).mean())
                risk = cfg["regret_fraction"] * benefit + ERR_TOL
                records[key].update(oracle_improvement=benefit, budget=risk, cuts={
                    order: calibration_scores(*trajectories[order], risk) for order in ORDERS})
        cuts = {order: {method: split_rank([records[p]["cuts"][order][method] for p in people[1]
                                           if "cuts" in records[p]], cfg["alpha"])
                        for method in CALIBRATED} for order in ORDERS}
        print("Frozen PAAL thresholds", cuts, "reference", reference, flush=True)
        for key in people[2]:
            data, records[key] = participant(archive, files[key], cfg)
            if len(data):
                trajectories, oracle, baselines = forecast_trace(data, cfg, model, readout)
                baseline = baselines[reference] - oracle
                benefit = float(baseline.mean())
                risk = cfg["regret_fraction"] * benefit + ERR_TOL
                records[key].update(oracle_mse=float(oracle.mean()), oracle_improvement=benefit, budget=risk, paths={
                    order: replay(*trajectories[order], baseline, risk, cuts[order]) for order in ORDERS})
    result = summarize(cfg, people, records, cuts, reference, train_mse)
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print_stats(result)


def print_stats(result):
    for key in ("eligible_test_people", "calibration_windows", "test_windows", "no_read_reference",
                "training_reference_mse", "cutoffs", "criteria", "primary_criteria_met", "paired"):
        print(key, result[key])
    for order in ORDERS:
        for method, row in result["outcomes"][order].items():
            print(order, method, row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("run", "stats"))
    if cli.parse_args().action == "run":
        run(json.loads(CONFIG.read_text()))
    else:
        print_stats(json.loads(RESULT.read_text()))
