"""Fit a single signed-gain regression for each chronological read stage."""

import argparse
from gzip import GzipFile
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd

from native_regret import quantiles
from native_stop import ERR_TOL, split_rank, system
from native_value import PRIORITIES, evaluate, scores, traces
from native_wisdm import fit


CONFIG = Path("configs/icml/native_gain.json")
CACHE = Path("cache/icml/native_gain")
RESULT = Path("results/icml/native_gain.json")
POLICIES = (*PRIORITIES, "learned")
CALIBRATED = (*POLICIES, "fixed_count")
METHODS = (*CALIBRATED, "full", "no_read")


def archive_path(cfg):
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / "capture24.zip"
    if not file.exists():
        staged = file.with_suffix(".zip.part")
        subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--retry-delay", "2",
                        "--connect-timeout", "30", "--max-time", "1500",
                        "--silent", "--show-error", "--output", str(staged), cfg["archive_url"]], check=True)
        with staged.open("rb") as handle:
            assert file_digest(handle, "sha256").hexdigest() == cfg["archive_sha256"]
        staged.replace(file)
    with file.open("rb") as handle:
        assert file_digest(handle, "sha256").hexdigest() == cfg["archive_sha256"]
    return file


def participant(archive, name, cfg):
    axes = cfg["axis_columns"]
    clock = cfg["timestamp_column"]
    with archive.open(name) as compressed:
        with GzipFile(fileobj=compressed) as raw:
            df = pd.read_csv(raw, usecols=[clock, *axes], nrows=cfg["raw_rows"])
    values = df[axes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    times = pd.to_datetime(df[clock], format="ISO8601", errors="coerce")
    valid = np.isfinite(values).all(axis=1) & times.notna().to_numpy()
    steps = np.diff(times.to_numpy(dtype="datetime64[ns]")) / np.timedelta64(1, "s")
    joined = (steps > 0) & (steps <= cfg["max_gap_seconds"]) & valid[:-1] & valid[1:]
    boundaries = np.r_[0, np.flatnonzero(~joined) + 1, len(valid)]
    windows = []
    used_stride_rows = 0
    size = cfg["window_frames"]
    for start, end in zip(boundaries, boundaries[1:]):
        if end == start or not valid[start]:
            continue
        segment = values[start:end:cfg["stride"]]
        used_stride_rows += len(segment)
        keep = len(segment) // size * size
        if keep:
            windows.append(segment[:keep].reshape(-1, size, 3))
    data = np.concatenate(windows) if windows else np.empty((0, size, 3))
    return data, dict(member=name, original_rows=len(valid), invalid_rows=int((~valid).sum()),
                      strided_rows=used_stride_rows, retained_rows=len(data) * size, windows=len(data))


def features(data, priority, prefix):
    stages = priority["next_value"].shape[1]
    changes = (np.diff(data, axis=1)**2).sum(axis=2)
    jump = changes[:, prefix - 2:prefix - 2 + stages]
    recent = np.column_stack([changes[:, end - 6:end].mean(axis=1)
                              for end in range(prefix - 1, prefix - 1 + stages)])
    return np.stack((priority["next_value"], priority["current_risk"], jump, recent), axis=-1)


def median_positive(pooled):
    return np.array([np.median(p[p > 0]) if np.any(p > 0) else 1. for p in pooled.T])


def log_features(x, scale):
    with np.errstate(divide="ignore"):
        return np.logaddexp(0., np.log(x) - np.log(scale))


def quadratic(x):
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((np.ones(len(x)), x, x[:, i] * x[:, j]))


def train_gain(features_by_subject, gains_by_subject, cfg):
    stages = gains_by_subject[0].shape[1]
    models = []
    for step in range(stages):
        output = [p[:, step] for p in gains_by_subject]
        input_data = [p[:, step] for p in features_by_subject]
        log_scale = median_positive(np.concatenate(input_data))
        logs = [log_features(x, log_scale) for x in input_data]
        mean = np.mean([x.mean(axis=0) for x in logs], axis=0)
        scale = np.sqrt(np.mean([((x-mean)**2).mean(axis=0) for x in logs], axis=0))
        scale[scale < ERR_TOL] = 1.
        design = [quadratic((x-mean)/scale) for x in logs]
        gram = np.mean([x.T@x/len(x) for x in design], axis=0)
        cross = np.mean([x.T@y/len(x) for x, y in zip(design, output)], axis=0)
        penalty = cfg["priority_ridge"] * np.eye(len(gram))
        penalty[0, 0] = 0.
        coef = np.linalg.solve(gram + penalty, cross)
        target_scale = np.sqrt(np.mean([(y**2).mean() for y in output]))
        models.append(dict(log_scale=log_scale, mean=mean, scale=scale, coefficient=coef,
                           target_scale=float(target_scale) if target_scale >= ERR_TOL else 1.))
    return models


def prediction(x, models):
    out = []
    for step, model in enumerate(models):
        logs = log_features(x[:, step], model["log_scale"])
        design = quadratic((logs-model["mean"])/model["scale"])
        signed_gain = design @ model["coefficient"]
        out.append(.5 + np.arctan(signed_gain/model["target_scale"]) / np.pi)
    return np.column_stack(out)


def fixed_volume(regret, priorities, acquired, learned_choice):
    floor, extra = acquired["floor"], acquired["extra"]
    last = regret.shape[1] - 1
    y = regret[:, floor] - regret[:, min(floor+1, last)]
    choices = {k: priorities[k][:, floor] for k in PRIORITIES if floor < last}
    choices["oracle"] = y
    out = {"learned": learned_choice["mean_regret"]}
    for k in (*PRIORITIES, "oracle"):
        order = np.argsort(-choices[k], kind="stable")[:extra] if extra else []
        gained = y[order].sum() / len(y) if extra else 0.
        out[k] = float(max(0., regret[:, floor].mean() - gained))
    assert out["oracle"] <= out["learned"] + ERR_TOL
    return out


def summarize(cfg, groups, people, cuts, reference, scales, models):
    test = [p for p in groups["test"] if people[p]["windows"]]
    cutoff_rank = int(np.ceil((1+sum("scores" in people[p] for p in groups["calibration"]))*(1-cfg["alpha"])))
    totals = {key: sum(people[p]["windows"] for p in ids) for key, ids in groups.items()}
    windows = totals["test"]
    frames = cfg["window_frames"] - cfg["prefix_frames"]
    full = frames * windows
    pilot = frames * totals["calibration"]
    fitting = frames * (totals["forecast"] + totals["priority"])
    base_gain = np.mean([people[p]["reference_improvement"] for p in test])
    avg_oracle = np.mean([people[p]["oracle_mse"] for p in test])
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    boot = rng.integers(len(test), size=(cfg["bootstrap_repetitions"], len(test)))
    outcomes = {}
    means = {}
    for name in METHODS:
        rows = [people[p]["outcomes"][name] for p in test]
        by_subject = np.array([row["frames"] / people[p]["windows"] for p, row in zip(test, rows)])
        means[name] = by_subject
        requests = sum(row["frames"] for row in rows)
        mean_regret = np.mean([row["mean_regret"] for row in rows])
        outcomes[name] = dict(
            mean_reads=float(by_subject.mean()), requests=requests,
            test_saving_interval=quantiles(1.-by_subject[boot].mean(axis=1)/frames),
            fleet_saving=(full-requests)/(full+pilot) if name != "no_read" else 1.,
            co_serving_training_saving=(full-requests)/(full+pilot+fitting) if name != "no_read" else 1.,
            extra_pilot_saving=(full-requests-(pilot if name in CALIBRATED else 0))/full,
            violations=sum(row["over_budget"] for row in rows), mean_regret=float(mean_regret),
            wrong_windows=sum(row["wrong_windows"] for row in rows),
            mean_mse=float(avg_oracle+mean_regret),
            retained_improvement=float(1.-mean_regret/base_gain) if base_gain else None)
    paired = {}
    for name in (*PRIORITIES, "fixed_count"):
        draws = means[name][boot].mean(axis=1)
        ratio = np.divide(means["learned"][boot].mean(axis=1), draws, out=np.ones_like(draws), where=draws > 0)
        denominator = means[name].mean()
        paired[name] = dict(saving=float(1.-means["learned"].mean()/denominator) if denominator else 0.,
                            interval=quantiles(1.-ratio))
    best = min(PRIORITIES, key=lambda k: outcomes[k]["mean_reads"])
    learned = outcomes["learned"]
    criteria = dict(
        eligible=len(test) >= cfg["minimum_test_people"],
        observed_safety=learned["violations"]/len(test) <= cfg["alpha"],
        fleet_saving=learned["fleet_saving"] >= cfg["minimum_fleet_saving"],
        matched_saving=all(paired[k]["saving"] >= cfg["minimum_matched_saving"] and paired[k]["interval"][0] > 0.
                           for k in (best, "fixed_count")))
    matched = {}
    for name in (*PRIORITIES, "learned", "oracle"):
        delta = np.array([people[p]["same_count"][name] for p in test])
        difference = np.array([people[p]["same_count"]["learned"] for p in test]) - delta
        matched[name] = dict(regret=float(delta.mean()), violations=int(sum(
            people[p]["same_count"][name] > people[p]["budget"] for p in test)),
            learned_minus_regret=float(difference.mean()), paired_interval=quantiles(difference[boot].mean(axis=1)))
    floor = min(frames, int(cuts["learned"])) if np.isfinite(cuts["learned"]) else frames
    floor_regret = [people[p]["outcomes"]["learned"]["mean_regret"]
                    + people[p]["outcomes"]["same_budget_diagnostic"]["realized_gain"] for p in test]
    floor_only = dict(
        frames=floor, violations=int(sum(r > people[p]["budget"] for r, p in zip(floor_regret, test))),
        mean_regret=float(np.mean(floor_regret)),
        retained_improvement=float(1.-np.mean(floor_regret)/base_gain) if base_gain else None,
        maximum_fleet_saving_at_floor=(frames-floor)*windows/(full+pilot),
        calibration_fixed_count_needs_more=sum(
            people[p]["scores"]["fixed_count"] > floor for p in groups["calibration"] if "scores" in people[p]))
    return dict(
        publisher_sha256=cfg["archive_sha256"], groups=groups, window_counts=totals, calibration_rank=cutoff_rank,
        eligible_test_people=len(test), no_read_reference=reference,
        cutoffs={k: v if np.isfinite(v) else None for k, v in cuts.items()},
        scales={k: v.tolist() for k, v in scales.items()},
        gain_models=[{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in row.items()} for row in models],
        outcomes=outcomes, paired=paired, lowest_read_priority_baseline=best,
        criteria=criteria, primary_passed=all(criteria.values()), same_count=matched,
        post_replay_floor_only=floor_only, people=people)


def run(cfg):
    ids = np.random.default_rng(cfg["split_seed"]).permutation(np.arange(1, 152)).tolist()
    nforecast = cfg["forecast_people"]
    npriority = nforecast + cfg["priority_people"]
    ncal = npriority + cfg["calibration_people"]
    groups = dict(forecast=ids[:nforecast], priority=ids[nforecast:npriority], calibration=ids[npriority:ncal],
                  test=ids[ncal:])
    people = {}
    with ZipFile(archive_path(cfg)) as archive:
        members = {}
        for name in archive.namelist():
            match = re.fullmatch(cfg["member_pattern"], name)
            if match:
                member_id = int(match[1])
                assert member_id not in members
                members[member_id] = name
        assert sorted(members)==list(range(1,152))
        forecast_cases = []
        for p in groups["forecast"]:
            data, people[p] = participant(archive, members[p], cfg)
            if len(data):
                forecast_cases.append(data)
        model = fit(forecast_cases, cfg)
        frames = cfg["window_frames"] - cfg["prefix_frames"]
        decoder = system(model["moment"], [np.arange(3 * k) for k in range(frames+1)])
        baseline = [traces(data, cfg, model, decoder)[-1] for data in forecast_cases]
        train_error = {m: np.mean([float(x[m].mean()) for x in baseline]) for m in ("fixed","prefix")}
        reference = min(train_error, key=train_error.get)
        priority_cases, xtrain, ytrain = [], [], []
        for p in groups["priority"]:
            data, people[p] = participant(archive, members[p], cfg)
            if len(data):
                regret, known, _, _ = traces(data, cfg, model, decoder)
                xtrain.append(features(data, known, cfg["prefix_frames"]))
                ytrain.append(regret[:,:-1]-regret[:,1:])
                priority_cases.append(known)
        value_models = train_gain(xtrain, ytrain, cfg)
        for p, x in zip(priority_cases, xtrain):
            p["learned"] = prediction(x, value_models)
        scales = {k: median_positive(np.concatenate([p[k] for p in priority_cases])) for k in POLICIES}
        for p in groups["calibration"]:
            data, people[p] = participant(archive, members[p], cfg)
            if len(data):
                regret, priority, oracle, baselines = traces(data, cfg, model, decoder)
                priority["learned"] = prediction(features(data, priority, cfg["prefix_frames"]), value_models)
                gain = float((baselines[reference]-oracle).mean())
                budget = cfg["regret_fraction"]*gain + ERR_TOL
                people[p].update(budget=budget, reference_improvement=gain, scores=scores(regret, priority, scales, budget))
        cuts = {name: split_rank([people[p]["scores"][name] for p in groups["calibration"]
                                  if "scores" in people[p]], cfg["alpha"]) for name in CALIBRATED}
        print("Frozen CAPTURE-24 cutoffs", cuts, flush=True)
        for p in groups["test"]:
            data, people[p] = participant(archive, members[p], cfg)
            if len(data):
                regret, priority, oracle, baselines = traces(data, cfg, model, decoder)
                priority["learned"] = prediction(features(data, priority, cfg["prefix_frames"]), value_models)
                baseline = baselines[reference]-oracle
                gain = float(baseline.mean())
                budget = cfg["regret_fraction"]*gain + ERR_TOL
                out = evaluate(regret, priority, scales, baseline, budget, cuts, primary="learned")
                matched = fixed_volume(regret, priority, out["same_budget_diagnostic"], out["learned"])
                people[p].update(budget=budget, reference_improvement=gain, oracle_mse=float(oracle.mean()),
                                 outcomes=out, same_count=matched)
    result = summarize(cfg, groups, people, cuts, reference, scales, value_models)
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    stats(result)


def stats(result):
    for key in ("window_counts", "eligible_test_people", "calibration_rank", "cutoffs", "outcomes",
                "lowest_read_priority_baseline", "paired", "criteria", "primary_passed", "same_count", "post_replay_floor_only"):
        print(key, result[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "stats"))
    if parser.parse_args().action == "run":
        run(json.loads(CONFIG.read_text()))
    else:
        stats(json.loads(RESULT.read_text()))
