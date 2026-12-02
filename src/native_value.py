"""Calibrate a single optional chronological sensor frame."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import ndtr

from native_regret import last_exceedance, quantiles
from native_stop import ERR_TOL, PAIR_ID, confidence_and_error, estimates, split_rank, system
from native_wisdm import fit, forecasts


CONFIG = Path("configs/icml/native_value.json")
CACHE = Path("cache/icml/native_value")
RESULT = Path("results/icml/native_value.json")
PRIORITIES = ("next_value", "current_risk", "confidence")
CALIBRATED = (*PRIORITIES, "fixed_count")
METHODS = (*CALIBRATED, "full", "no_read")


def source(cfg):
    CACHE.mkdir(parents=True, exist_ok=True)
    final = CACHE / cfg["archive_name"]
    if not final.exists():
        pending = final.with_suffix(".zip.part")
        subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--max-time", "220",
                        "--silent", "--show-error", "--output", str(pending), cfg["archive_url"]], check=True)
        with pending.open("rb") as inp:
            assert file_digest(inp, "sha256").hexdigest() == cfg["archive_sha256"]
        pending.replace(final)
    with final.open("rb") as inp:
        assert file_digest(inp, "sha256").hexdigest() == cfg["archive_sha256"]
    return final


def participant(archive, member, cfg):
    cols = cfg["acceleration_columns"]
    clock = cfg["timestamp_column"]
    with archive.open(member) as stream:
        frame = pd.read_csv(stream, usecols=[clock, *cols])
    data = frame[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    stamps = pd.to_datetime(frame[clock], format=cfg["timestamp_format"], errors="coerce")
    valid = np.isfinite(data).all(axis=1) & stamps.notna().to_numpy()
    steps = np.diff(stamps.to_numpy(dtype="datetime64[ns]")) / np.timedelta64(1, "s")
    continuous = (steps > 0.) & (steps <= cfg["max_gap_seconds"])
    edges = np.flatnonzero(~(continuous & valid[:-1] & valid[1:])) + 1
    boundaries = np.concatenate(([0], edges, [len(data)]))
    size = cfg["window_frames"]
    portions = [data[start:start + (end - start) // size * size].reshape(-1, size, 3)
                for start, end in zip(boundaries, boundaries[1:]) if end - start >= size and valid[start]]
    windows = np.concatenate(portions) if portions else np.empty((0, size, 3))
    return windows, dict(member=member, input_frames=len(data), invalid_frames=int((~valid).sum()),
                         retained_frames=len(windows) * size, windows=len(windows))


def positive_normal_gain(gap, variance):
    """Expected improvement against a rival with current nonnegative score gap."""
    scale = np.sqrt(np.maximum(variance, 0.))
    z = np.divide(gap, scale, out=np.zeros_like(gap), where=scale > 0.)
    result = scale * np.exp(-0.5 * z**2) / np.sqrt(2. * np.pi) - gap * ndtr(-z)
    return np.maximum(result, 0.)


def traces(data, cfg, model, decoder):
    issued, target = forecasts(data, cfg["prefix_frames"], model["ridge"])
    center = issued[..., -1] + model["residual_mean"]
    losses = ((issued - target[..., None])**2).mean(axis=1)
    all_regret = []
    all_priority = {name: [] for name in PRIORITIES}
    root_losses = []
    for start in range(0, len(data), 128):
        batch = slice(start, start + 128)
        predicted, variance = estimates(issued[batch], center[batch], target[batch], decoder)
        complete = losses[batch]
        label, confidence, regret, *_ = confidence_and_error(predicted, variance, complete, predicted.shape[1] - 1)
        regret[:, -1] = 0.
        winners = label[:, :-1]
        gaps = predicted[:, :-1] - np.take_along_axis(predicted[:, :-1], winners[..., None], axis=2)
        pair_map = PAIR_ID[winners, :]
        next_var = variance[:, :-1] - variance[:, 1:]
        assert next_var.min() >= -1e-11
        for name, matrix in (("next_value", next_var), ("current_risk", variance[:, :-1])):
            values = positive_normal_gain(gaps, np.take_along_axis(matrix, pair_map, axis=2))
            np.put_along_axis(values, winners[..., None], 0., axis=2)
            all_priority[name].append(values.max(axis=2))
        all_priority["confidence"].append(1. / (1. + confidence[:, :-1]))
        all_regret.append(regret)
        root_losses.append(complete[np.arange(len(complete)), label[:, 0]])
    return (np.concatenate(all_regret), {m: np.concatenate(all_priority[m]) for m in PRIORITIES},
            losses.min(axis=1), dict(fixed=losses[:, model["fixed"]], prefix=np.concatenate(root_losses)))


def switch_indices(values, scales):
    return np.arange(values.shape[1]) + 0.25 + 0.5 * scales / (scales + values)


def scores(regret, priorities, scales, budget):
    unsafe = np.flatnonzero(regret.mean(axis=0) > budget)
    fixed = int(unsafe[-1]) + 1 if len(unsafe) else 0
    out = {"fixed_count": fixed}
    for name in priorities:
        upper = switch_indices(priorities[name], scales[name])
        lower = np.column_stack((np.zeros(len(regret)), upper[:, :-1]))
        out[name] = last_exceedance(lower, upper, regret[:, :-1] / len(regret), budget)
    return out


def evaluate(regret, priorities, scales, baseline, budget, cuts, primary="next_value"):
    last = regret.shape[1] - 1
    states = {name: (switch_indices(priorities[name], scales[name]) <= cuts[name]).sum(axis=1)
              for name in priorities}
    states.update(fixed_count=np.full(len(regret), min(last, cuts["fixed_count"]), dtype=int),
                  full=np.full(len(regret), last, dtype=int), no_read=np.zeros(len(regret), dtype=int))
    result = {}
    for name, reads in states.items():
        loss = baseline if name == "no_read" else regret[np.arange(len(regret)), reads]
        result[name] = dict(frames=int(reads.sum()), mean_regret=float(loss.mean()),
                            over_budget=bool(loss.mean() > budget),
                            wrong_windows=int((loss > ERR_TOL).sum()),
                            fewer_than_full=int((reads < last).sum()))
    selected = states[primary]
    floor = min(last, int(cuts[primary])) if np.isfinite(cuts[primary]) else last
    extra = int((selected > floor).sum())
    gain = regret[:, floor] - regret[:, min(floor + 1, last)]
    actual = float(gain[selected > floor].sum() / len(gain))
    oracle = float(np.sort(gain)[-extra:].sum() / len(gain)) if extra else 0.
    oracle_regret = max(0., float(regret[:, floor].mean()) - oracle)
    result["same_budget_diagnostic"] = dict(floor=floor, extra=extra, realized_gain=actual, oracle_gain=oracle,
                                           oracle_regret=oracle_regret, oracle_over_budget=oracle_regret > budget)
    return result


def summarize(cfg, groups, people, cuts, scales, reference, reference_losses):
    calibration = groups["calibration"]
    test = [p for p in groups["test"] if people[p]["windows"]]
    calibration_windows = sum(people[p]["windows"] for p in calibration)
    test_windows = sum(people[p]["windows"] for p in test)
    frames = cfg["window_frames"] - cfg["prefix_frames"]
    pilot, total = frames * calibration_windows, frames * test_windows
    avg_oracle = np.mean([people[p]["oracle_mse"] for p in test])
    avail = np.mean([people[p]["oracle_improvement"] for p in test])
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    boot = rng.integers(len(test), size=(cfg["bootstrap_repetitions"], len(test)))
    outcomes = {}
    reads = {}
    for name in METHODS:
        rows = [people[p]["outcomes"][name] for p in test]
        means = np.array([r["frames"] / people[p]["windows"] for p, r in zip(test, rows)])
        reads[name] = means
        cost = sum(r["frames"] for r in rows)
        regret = np.mean([r["mean_regret"] for r in rows])
        outcomes[name] = dict(
            mean_frames=float(means.mean()), request_count=cost,
            test_frame_saving_ci=quantiles(1. - means[boot].mean(axis=1) / frames),
            fleet_saving=(total - cost) / (pilot + total) if name != "no_read" else 1.,
            extra_pilot_saving=(total - cost - (pilot if name in CALIBRATED else 0)) / total,
            over_budget_subjects=sum(r["over_budget"] for r in rows),
            wrong_windows=sum(r["wrong_windows"] for r in rows),
            fewer_than_full_windows=sum(r["fewer_than_full"] for r in rows),
            mean_mse=float(avg_oracle + regret), mean_regret=float(regret),
            recovered_oracle_gain=float(1. - regret / avail) if avail else None)
    primary = outcomes["next_value"]
    main = reads["next_value"]
    paired = {}
    for name in ("fixed_count", "current_risk", "confidence"):
        other = reads[name]
        boot_denom = other[boot].mean(axis=1)
        ratio = np.divide(main[boot].mean(axis=1), boot_denom,
                          out=np.ones_like(boot_denom), where=boot_denom > 0.)
        paired[name] = dict(saving=float(1. - main.mean() / other.mean()) if np.any(other) else 0.,
                            interval=quantiles(1. - ratio))
    criteria = dict(
        enough_test_people=len(test) >= cfg["minimum_test_people"],
        observed_safety=primary["over_budget_subjects"] / len(test) <= cfg["alpha"],
        fleet_saving=primary["fleet_saving"] >= cfg["minimum_fleet_saving"],
        test_saving_ci=primary["test_frame_saving_ci"][0] > 0.,
        matched_saving={name: pair["saving"] >= cfg["minimum_matched_saving"] and pair["interval"][0] > 0.
                        for name, pair in paired.items()})
    passed = all(val for key, val in criteria.items() if key != "matched_saving") and all(criteria["matched_saving"].values())
    hindsight = [people[p]["outcomes"]["same_budget_diagnostic"] for p in test]
    return dict(
        publisher_sha256=cfg["archive_sha256"], people_splits=groups, n_test_people=len(test),
        calibration_windows=calibration_windows, test_windows=test_windows, no_read_reference=reference,
        training_reference_losses=reference_losses, training_scales={m: s.tolist() for m, s in scales.items()},
        cutoffs={m: v if np.isfinite(v) else None for m, v in cuts.items()},
        outcomes=outcomes, paired=paired, criteria=criteria, primary_passed=passed,
        hindsight_same_number=dict(
            **{k: float(np.mean([row[k] for row in hindsight])) for k in ("realized_gain", "oracle_gain", "oracle_regret")},
            extra_requests=sum(row["extra"] for row in hindsight),
            oracle_over_budget_subjects=sum(row["oracle_over_budget"] for row in hindsight)), people=people)


def run(cfg):
    with ZipFile(source(cfg)) as archive:
        files = {}
        for name in archive.namelist():
            match = re.fullmatch(cfg["member_pattern"], name)
            if match:
                key = int(match[1])
                assert key not in files
                files[key] = name
        assert len(files) == 39
        order = np.random.default_rng(cfg["split_seed"]).permutation(sorted(files)).tolist()
        ntrain = cfg["training_people"]
        ncal = ntrain + cfg["calibration_people"]
        groups = dict(train=order[:ntrain], calibration=order[ntrain:ncal], test=order[ncal:])
        training = []
        people = {}
        for p in groups["train"]:
            data, people[p] = participant(archive, files[p], cfg)
            if len(data):
                training.append(data)
        model = fit(training, cfg)
        last = cfg["window_frames"] - cfg["prefix_frames"]
        decoder = system(model["moment"], [np.arange(3 * count) for count in range(last + 1)])
        pilot = [traces(data, cfg, model, decoder) for data in training]
        reference_losses = {m: float(np.mean([x[3][m].mean() for x in pilot])) for m in ("fixed", "prefix")}
        reference = min(reference_losses, key=reference_losses.get)
        scales = {}
        for name in PRIORITIES:
            p = np.concatenate([x[1][name] for x in pilot])
            scales[name] = np.array([np.median(values[values > 0.]) if (values > 0.).any() else 1. for values in p.T])
        for p in groups["calibration"]:
            data, people[p] = participant(archive, files[p], cfg)
            if len(data):
                regret, priorities, oracle, baselines = traces(data, cfg, model, decoder)
                gain = float((baselines[reference] - oracle).mean())
                budget = cfg["regret_fraction"] * gain + ERR_TOL
                people[p].update(oracle_improvement=gain, budget=budget, scores=scores(regret, priorities, scales, budget))
        cuts = {m: split_rank([people[p]["scores"][m] for p in groups["calibration"] if "scores" in people[p]],
                             cfg["alpha"]) for m in CALIBRATED}
        print("Frozen OxWalk cutoffs", cuts, "reference", reference, flush=True)
        for p in groups["test"]:
            data, people[p] = participant(archive, files[p], cfg)
            if len(data):
                regret, priorities, oracle, baselines = traces(data, cfg, model, decoder)
                baseline = baselines[reference] - oracle
                gain = float(baseline.mean())
                budget = cfg["regret_fraction"] * gain + ERR_TOL
                people[p].update(oracle_mse=float(oracle.mean()), oracle_improvement=gain, budget=budget,
                                 outcomes=evaluate(regret, priorities, scales, baseline, budget, cuts))
    result = summarize(cfg, groups, people, cuts, scales, reference, reference_losses)
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    stats(result)


def stats(result):
    for name in ("n_test_people", "calibration_windows", "test_windows", "no_read_reference",
                 "cutoffs", "outcomes", "paired", "criteria", "primary_passed", "hindsight_same_number"):
        print(name, result[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "stats"))
    if parser.parse_args().action == "run":
        run(json.loads(CONFIG.read_text()))
    else:
        stats(json.loads(RESULT.read_text()))
