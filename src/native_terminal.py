"""Calibrate a single terminal completion gate after four chronological reads."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd

from native_gain import features, prediction, train_gain
from native_regret import quantiles
from native_stop import ERR_TOL, split_rank, system
from native_value import scores, traces
from native_wisdm import fit


CONFIG = Path("configs/icml/native_terminal.json")
CACHE = Path("cache/icml/native_terminal")
RESULT = Path("results/icml/native_terminal.json")
BASELINES = ("current_risk", "confidence", "uniform")
PRIORITIES = ("learned", *BASELINES)
CALIBRATED = (*PRIORITIES, "fixed_count")
METHODS = (*CALIBRATED, "full", "no_read")


def source(cfg):
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / "ku-har.zip"
    if not file.exists():
        pending = file.with_suffix(".zip.part")
        subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--connect-timeout", "25",
                        "--max-time", "250", "--silent", "--show-error",
                        "--output", str(pending), cfg["archive_url"]], check=True)
        with pending.open("rb") as inp:
            assert file_digest(inp, "sha256").hexdigest() == cfg["archive_sha256"]
        pending.replace(file)
    assert file.stat().st_size == cfg["archive_bytes"]
    with file.open("rb") as inp:
        assert file_digest(inp, "sha256").hexdigest() == cfg["archive_sha256"]
    return file


def participant(archive, member_names, cfg):
    size = cfg["window_frames"]
    windows = []
    n_rows = invalid = retained = 0
    for name in member_names:
        with archive.open(name) as sample:
            df = pd.read_csv(sample, header=None, usecols=[0, 1, 2, 3])
        raw = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        times = raw[:, 0] * cfg["clock_to_milliseconds"]
        tolerance = cfg["time_comparison_tolerance_ms"]
        values = raw[:, 1:] / cfg["gravity"]
        valid = np.isfinite(raw).all(axis=1)
        diffs = np.diff(times)
        connected = (diffs > 0) & (diffs <= cfg["time_gap_ms"] + tolerance) & valid[:-1] & valid[1:]
        boundaries = np.r_[0, np.flatnonzero(~connected) + 1, len(valid)]
        n_rows += len(valid)
        invalid += int((~valid).sum())
        for lo, hi in zip(boundaries, boundaries[1:]):
            if hi == lo or not valid[lo]:
                continue
            segment = times[lo:hi]
            kept = []
            j = 0
            while j < len(segment):
                kept.append(j + lo)
                j = int(np.searchsorted(segment, segment[j] + cfg["retained_spacing_ms"] - tolerance))
            retained += len(kept)
            n_complete = len(kept) // size * size
            if n_complete:
                windows.append(values[kept[:n_complete]].reshape(-1, size, 3))
    result = np.concatenate(windows) if windows else np.empty((0, size, 3))
    return result, dict(recordings=len(member_names), raw_rows=n_rows, invalid_rows=invalid,
                        available_after_subsample=retained, used_rows=len(result) * size, windows=len(result))


def first_unsafe_priority(priority, regret, budget):
    """Safe thresholds buy all values at or above the first unsafe priority."""
    order = np.argsort(priority, kind="stable")
    values, starts = np.unique(priority[order], return_index=True)
    remaining = np.cumsum(np.add.reduceat(regret[order], starts)) / len(regret)
    unsafe = np.flatnonzero(remaining > budget)
    return float(values[unsafe[0]]) if len(unsafe) else np.inf


def four_frame_priorities(data, known, model, cfg):
    floor = cfg["floor_frames"]
    x = features(data, known, cfg["prefix_frames"])[:, floor:floor + 1]
    priority = dict(learned=prediction(x, model)[:, 0])
    priority.update({name: known[name][:, floor] for name in ("current_risk", "confidence")})
    priority["uniform"] = np.random.default_rng(cfg["uniform_seed"]).random(len(data))
    return priority


def summarize_window_choices(regret, baseline, priority, budget, cuts, floor, primary="learned"):
    last = regret.shape[1] - 1
    full = np.full(len(regret), last)
    fixed = np.full(len(regret), min(last, cuts["fixed_count"]), dtype=int)
    outcomes = {}
    decisions = {name: np.where(value >= -cuts[name], full, floor) for name, value in priority.items()}
    decisions.update(fixed_count=fixed, full=full, no_read=np.zeros(len(regret), dtype=int))
    for name, frames in decisions.items():
        loss = baseline if name == "no_read" else regret[np.arange(len(regret)), frames]
        outcomes[name] = dict(
            frames=int(frames.sum()), over_budget=bool(loss.mean() > budget), mean_regret=float(loss.mean()),
            wrong_windows=int((loss > ERR_TOL).sum()), completed_windows=int((frames == full).sum()))
    optional_count = outcomes[primary]["completed_windows"]
    total_floor_loss = regret[:, floor].sum()
    equal_cost = {primary: outcomes[primary]["mean_regret"]}
    options = {**{key: values for key,values in priority.items() if key != primary}, "oracle": regret[:, floor]}
    for key, value in options.items():
        chosen = np.argsort(-value, kind="stable")[:optional_count]
        reduced = total_floor_loss - regret[chosen, floor].sum()
        equal_cost[key] = float(max(0., reduced / len(regret)))
    assert equal_cost["oracle"] <= equal_cost[primary] + ERR_TOL
    ordered_losses = np.sort(regret[:, floor])[::-1]
    gain = np.r_[0., np.cumsum(ordered_losses)]
    needed = total_floor_loss - len(regret) * budget
    oracle_min = min(len(regret), int(np.searchsorted(gain, needed)))
    return outcomes, equal_cost, oracle_min


def aggregate(cfg, groups, people, cuts, reference, learning):
    test = [p for p in groups["test"] if people[p]["windows"]]
    windows = {name: sum(people[p]["windows"] for p in ids) for name, ids in groups.items()}
    full = cfg["window_frames"] - cfg["prefix_frames"]
    available = np.mean([people[p]["reference_improvement"] for p in test])
    oracle_mean = float(np.mean([people[p]["oracle_mse"] for p in test]))
    test_full = full * windows["test"]
    cal_full = full * windows["calibration"]
    training_full = full * (windows["forecast"] + windows["priority"])
    all_in_full = test_full + cal_full + training_full
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    boot = rng.integers(len(test), size=(cfg["bootstrap_repetitions"], len(test)))
    result = {}
    reads = {}
    for name in METHODS:
        details = [people[p]["outcomes"][name] for p in test]
        counts = np.array([d["frames"] / people[p]["windows"] for d, p in zip(details, test)])
        reads[name] = counts
        requests = sum(d["frames"] for d in details)
        saved = test_full - requests
        mean_regret = np.mean([d["mean_regret"] for d in details])
        result[name] = dict(
            mean_reads=float(counts.mean()), requests=requests,
            test_read_saving_interval=quantiles(1. - counts[boot].mean(axis=1) / full),
            violations=sum(d["over_budget"] for d in details), wrong_windows=sum(d["wrong_windows"] for d in details),
            completed_windows=sum(d["completed_windows"] for d in details),
            mean_regret=float(mean_regret), mean_mse=float(oracle_mean + mean_regret),
            retained_improvement=float(1. - mean_regret / available) if available else None,
            all_in_saving=saved / all_in_full if name != "no_read" else 1.,
            calibration_co_service_saving=saved / (test_full + cal_full) if name != "no_read" else 1.,
            external_training_and_calibration_saving=(saved-(training_full+cal_full if name in CALIBRATED else 0))/test_full)
    paired = {}
    learned = reads["learned"]
    for name in (*BASELINES, "fixed_count"):
        base = reads[name]
        with np.errstate(divide="ignore", invalid="ignore"):
            boot_base = base[boot].mean(axis=1)
            ratio = np.divide(learned[boot].mean(axis=1), boot_base,
                              out=np.ones_like(boot_base), where=boot_base > 0)
        mean = base.mean()
        paired[name] = dict(saving=float(1. - learned.mean() / mean) if mean else 0.,
                            interval=quantiles(1. - ratio))
    lowest = min(BASELINES, key=lambda name: result[name]["mean_reads"])
    primary = result["learned"]
    checks = dict(
        eligible_people=len(test) >= cfg["minimum_test_people"],
        eligible_error=primary["violations"]/len(test) <= cfg["alpha"],
        all_in_saving=primary["all_in_saving"] >= cfg["minimum_all_in_saving"],
        matched_saving=all(paired[key]["saving"] >= cfg["minimum_matched_saving"] and paired[key]["interval"][0] > 0.
                           for key in (lowest, "fixed_count")))
    matched = {}
    learned_regret = np.array([people[p]["same_optional_count"]["learned"] for p in test])
    for name in (*PRIORITIES, "oracle"):
        regret = np.array([people[p]["same_optional_count"][name] for p in test])
        delta = learned_regret - regret
        matched[name] = dict(mean_regret=float(regret.mean()),
                             learned_minus_regret=float(delta.mean()),
                             paired_interval=quantiles(delta[boot].mean(axis=1)),
                             violations=int(sum(r > people[p]["budget"] for r, p in zip(regret, test))))
    floor = cfg["floor_frames"]
    hindsight_pairs = sum(people[p]["hindsight_min_completions"] for p in test)
    strict = [people[p]["post_replay_max_rank"] for p in test]
    stricter_requests = sum(row["frames"] for row in strict)
    max_rank = dict(
        requests=stricter_requests, all_in_saving=(test_full-stricter_requests)/all_in_full,
        violations=sum(row["over_budget"] for row in strict))
    theoretical_requests = floor * windows["test"] + (full-floor) * hindsight_pairs
    return dict(
        source_sha256=cfg["archive_sha256"], people_groups=groups, windows=windows, no_read_reference=reference,
        calibration_rank=int(np.ceil((1 + sum("scores" in people[p] for p in groups["calibration"])) * (1.-cfg["alpha"]))),
        cutoffs={key: (v if np.isfinite(v) else str(v)) for key, v in cuts.items()}, eligible_test_people=len(test),
        learned_fit=[{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in rec.items()} for rec in learning],
        outcomes=result, lowest_cost_priority=lowest, paired=paired, criteria=checks, primary_passed=all(checks.values()),
        same_optional_count=matched, hindsight_min_completions=hindsight_pairs,
        hindsight_saving_all_in=(test_full-theoretical_requests)/all_in_full,
        post_replay_max_rank=max_rank, people=people)


def run(cfg):
    people = {}
    floor = cfg["floor_frames"]
    final = cfg["window_frames"] - cfg["prefix_frames"]
    with ZipFile(source(cfg)) as archive:
        members = {}
        for name in sorted(archive.namelist()):
            if name.endswith(".csv"):
                found = re.fullmatch(cfg["member_pattern"], name)
                assert found, name
                members.setdefault(int(found[1]), []).append(name)
        assert len(members) == cfg["available_people"]
        order = np.random.default_rng(cfg["seed"]).permutation(sorted(members)).tolist()
        nforecast = cfg["forecast_people"]
        nfit = nforecast + cfg["priority_people"]
        ncal = nfit + cfg["calibration_people"]
        groups = dict(forecast=order[:nforecast], priority=order[nforecast:nfit],
                      calibration=order[nfit:ncal], test=order[ncal:])
        forecast_rows = []
        for person in groups["forecast"]:
            data, people[person] = participant(archive, members[person], cfg)
            if len(data):
                forecast_rows.append(data)
        model = fit(forecast_rows, cfg)
        decoder = system(model["moment"], [np.arange(3 * k) for k in range(final+1)])
        refs = [traces(carried, cfg, model, decoder)[-1] for carried in forecast_rows]
        train_loss = {key: np.mean([p[key].mean() for p in refs]) for key in ("fixed", "prefix")}
        reference = min(train_loss, key=train_loss.get)
        xtrain, ytrain = [], []
        for person in groups["priority"]:
            data, people[person] = participant(archive, members[person], cfg)
            if len(data):
                regret, known, _, _ = traces(data, cfg, model, decoder)
                xtrain.append(features(data, known, cfg["prefix_frames"])[:, floor:floor + 1])
                ytrain.append(regret[:, floor:floor + 1])
        priority_model = train_gain(xtrain, ytrain, cfg)
        cal_scores = {key: [] for key in CALIBRATED}
        for person in groups["calibration"]:
            data, people[person] = participant(archive, members[person], cfg)
            if len(data):
                regret, known, oracle, baselines = traces(data, cfg, model, decoder)
                improvement = float((baselines[reference] - oracle).mean())
                budget = cfg["regret_fraction"] * improvement + ERR_TOL
                values = four_frame_priorities(data, known, priority_model, cfg)
                score = {name: -first_unsafe_priority(p, regret[:, floor], budget) for name, p in values.items()}
                score.update(scores(regret, {}, {}, budget))
                people[person].update(budget=budget, reference_improvement=improvement,
                                      scores={k: v if np.isfinite(v) else str(v) for k, v in score.items()})
                for name, value in score.items():
                    cal_scores[name].append(value)
        cuts = {key: split_rank(values, cfg["alpha"]) for key, values in cal_scores.items()}
        strict_cut = max(cal_scores["learned"], default=np.inf)
        print("Frozen KU-HAR terminal cutoffs", cuts, "reference", reference, flush=True)
        for person in groups["test"]:
            data, people[person] = participant(archive, members[person], cfg)
            if len(data):
                regret, known, oracle, baselines = traces(data, cfg, model, decoder)
                baseline = baselines[reference] - oracle
                gain = float(baseline.mean())
                budget = cfg["regret_fraction"] * gain + ERR_TOL
                values = four_frame_priorities(data, known, priority_model, cfg)
                performance, equal_cost, optimistic_count = summarize_window_choices(
                    regret, baseline, values, budget, cuts, floor)
                strict_reads = values["learned"] >= -strict_cut
                strict_regret = float(np.where(strict_reads, 0., regret[:, floor]).mean())
                people[person].update(
                    budget=budget, oracle_mse=float(oracle.mean()), reference_improvement=gain,
                    outcomes=performance, same_optional_count=equal_cost, hindsight_min_completions=optimistic_count,
                    post_replay_max_rank=dict(frames=floor*len(data)+(final-floor)*int(strict_reads.sum()),
                                              over_budget=bool(strict_regret > budget)))
    result = aggregate(cfg, groups, people, cuts, reference, priority_model)
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    report(result)


def report(result):
    for key in ("eligible_test_people", "windows", "calibration_rank", "cutoffs", "outcomes",
                "lowest_cost_priority", "paired", "criteria", "primary_passed", "same_optional_count",
                "hindsight_min_completions", "hindsight_saving_all_in", "post_replay_max_rank"):
        print(key, result[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "stats"))
    if parser.parse_args().action == "run":
        run(json.loads(CONFIG.read_text()))
    else:
        report(json.loads(RESULT.read_text()))
