"""Verify forecasts with whole buffered frames from new WISDM participants."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

from native_chrono import record_scores
from native_sparsecal import bottleneck, layers
from native_stop import ERR_TOL, confidence_and_error, estimates, path, split_rank, system


CONFIG = Path("configs/icml/native_wisdm.json")
OUT = Path("results/icml")
ARCHIVE = Path("cache/icml/native_wisdm/wisdm-uci.zip")
MODELS = ("persistence", "ridge4", "ridge18")
METHODS = ("buffered", "buffered_band", "chronological", "chronological_band", "fixed", "full")


def input_archive(cfg):
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        pending = ARCHIVE.with_suffix(".zip.part")
        urlretrieve(cfg["dataset_url"], pending)
        pending.replace(ARCHIVE)
    with ARCHIVE.open("rb") as handle:
        digest = sha256()
        for chunk in iter(lambda: handle.read(2**20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == cfg["archive_sha256"], "Unexpected WISDM archive digest"
    return ARCHIVE


@contextmanager
def raw_archive(file):
    with ZipFile(file) as outer:
        embedded = [p for p in outer.namelist() if p.endswith("/wisdm-dataset.zip")
                    or p == "wisdm-dataset.zip"]
        if embedded:
            assert len(embedded) == 1
            with ZipFile(io.BytesIO(outer.read(embedded[0]))) as inner:
                yield inner
        else:
            yield outer


def participant(archive, key, cfg):
    members = [p for p in archive.namelist()
               if re.search(rf"(?:^|/)data_{key}_accel_phone\.txt$", p)]
    if not members:
        return np.empty((0, cfg["window_frames"], 3)), {"source": None, "attempted_frames": 0}
    member, = members
    block = []
    windows = []
    attempted = malformed = discontinuities = 0
    previous = None
    size = cfg["window_frames"]
    with archive.open(member) as raw:
        for line in raw:
            for row in line.strip().split(b";"):
                if not row.strip():
                    continue
                attempted += 1
                try:
                    person, activity, time, x, y, z = row.split(b",")
                    t = int(time)
                    reading = (float(x), float(y), float(z))
                    if int(person) != key or len(activity) != 1 or not all(map(math.isfinite, reading)):
                        raise ValueError("invalid record")
                except ValueError:
                    malformed += 1
                    block.clear()
                    previous = None
                    continue
                if previous is not None:
                    prior_activity, prior_t = previous
                    if activity != prior_activity or not 0 < t - prior_t <= cfg["maximum_gap_ns"]:
                        discontinuities += 1
                        block.clear()
                previous = activity, t
                block.append(reading)
                if len(block) == size:
                    windows.append(block)
                    block = []
    data = np.asarray(windows, dtype=float).reshape(-1, size, 3) / cfg["acceleration_divisor"]
    return data, dict(source=member, attempted_frames=attempted, malformed_frames=malformed,
                      discontinuities=discontinuities, retained_frames=size * len(data), windows=len(data))


def features(data, prefix, history):
    latest = data[:, prefix - 1]
    change = data[:, prefix - history:prefix - 1] - latest[:, None]
    return np.column_stack((latest, change.reshape(len(data), 3 * (history - 1))))


def centered_targets(data, prefix):
    return (data[:, prefix:] - data[:, prefix - 1:prefix]).reshape(len(data), -1)


def fit(training, cfg):
    prefix = cfg["prefix_frames"]
    targets = [centered_targets(data, prefix) for data in training]
    ridge = []
    for history in cfg["histories"]:
        designs = [features(data, prefix, history) for data in training]
        center = np.mean([design.mean(axis=0) for design in designs], axis=0)
        scale = np.sqrt(np.mean([((design - center) ** 2).mean(axis=0) for design in designs], axis=0))
        scale = np.where(scale < 1e-12, 1., scale)
        designs = [np.column_stack((np.ones(len(x)), (x - center) / scale)) for x in designs]
        gram = np.mean([x.T @ x / len(x) for x in designs], axis=0)
        cross = np.mean([x.T @ y / len(x) for x, y in zip(designs, targets)], axis=0)
        penalty = cfg["ridge"] * np.eye(gram.shape[0])
        penalty[0, 0] = 0.
        coefficient = np.linalg.solve(gram + penalty, cross)
        ridge.append(dict(history=history, center=center, scale=scale, coefficient=coefficient))
    training_errors = []
    residuals = []
    for data in training:
        issued, target = forecasts(data, prefix, ridge)
        training_errors.append(((target[..., None] - issued) ** 2).mean(axis=(0, 1)))
        residuals.append(target - issued[..., -1])
    residual_mean = np.mean([r.mean(axis=0) for r in residuals], axis=0)
    centered = [r - residual_mean for r in residuals]
    moment = np.mean([r.T @ r / len(r) for r in centered], axis=0)
    moment += cfg["covariance_diagonal_fraction"] * np.trace(moment) / len(moment) * np.eye(len(moment))
    training_mse = np.mean(training_errors, axis=0)
    return dict(ridge=ridge, residual_mean=residual_mean, moment=moment,
                training_mse=training_mse, fixed=int(training_mse.argmin()))


def forecasts(data, prefix, models):
    target = data[:, prefix:].reshape(len(data), -1)
    last = np.tile(data[:, prefix - 1], (1, data.shape[1] - prefix))
    issued = [last]
    for fit in models:
        x = (features(data, prefix, fit["history"]) - fit["center"]) / fit["scale"]
        issued.append(last + fit["coefficient"][0] + x @ fit["coefficient"][1:])
    return np.stack(issued, axis=-1), target


def graph(cfg, moment):
    frames = cfg["window_frames"] - cfg["prefix_frames"]
    bits = 1 << np.arange(frames)
    masks = np.arange(2**frames)
    columns = np.arange(3 * frames).reshape(frames, 3)
    subsets = [columns[(mask & bits) != 0].ravel() for mask in masks]
    return bits, system(moment, subsets), layers(frames)


def score(data, cfg, model, readout, cuts=None):
    bits, transform, hierarchy = readout
    full = int(bits.sum())
    chronology = np.concatenate(([0], np.cumsum(bits)))
    issued, target = forecasts(data, cfg["prefix_frames"], model["ridge"])
    anchor = issued[..., -1] + model["residual_mean"]
    complete = ((target[..., None] - issued) ** 2).mean(axis=1)
    scores = dict.fromkeys(METHODS[:4], 0.)
    counts = {method: dict(frames=0, wrong=0, early=0, mse=0., regret=0.)
              for method in METHODS}
    for start in range(0, len(data), 64):
        batch = slice(start, start + 64)
        calculated, variance = estimates(issued[batch], anchor[batch], target[batch], transform)
        truth = complete[batch]
        label, confidence, regret, _, _, band, _ = confidence_and_error(calculated, variance, truth, full)
        _, _, _, _, _, chrono_band, _ = confidence_and_error(
            calculated[:, chronology], variance[:, chronology], truth, len(bits))
        if cuts is None:
            reachable = confidence > bottleneck(confidence, hierarchy)
            wrong = regret[:, :full] > ERR_TOL
            scores["buffered"] = max(scores["buffered"], float(
                np.where(wrong & reachable[:, :full], confidence[:, :full], 0.).max()))
            scores["buffered_band"] = max(scores["buffered_band"], float(band.max()))
            scores["chronological"] = max(scores["chronological"], float(record_scores(
                confidence[:, chronology[:-1]], wrong[:, chronology[:-1]]).max()))
            scores["chronological_band"] = max(scores["chronological_band"], float(chrono_band.max()))
            continue
        greedy = path(label, variance, bits)
        time_order = np.broadcast_to(chronology, greedy.shape)
        row = np.arange(len(truth))
        oracle = truth.argmin(axis=1)
        for method in METHODS:
            if method == "fixed":
                step = np.zeros(len(truth), dtype=int)
                choice = np.full(len(truth), model["fixed"], dtype=int)
            elif method == "full":
                step = np.full(len(truth), len(bits), dtype=int)
                choice = oracle
            else:
                visits = greedy if method.startswith("buffered") else time_order
                eligible = np.take_along_axis(confidence, visits, axis=1) > cuts[method]
                eligible[:, -1] = True
                step = eligible.argmax(axis=1)
                choice = np.where(step == len(bits), oracle, label[row, visits[row, step]])
            mse = truth[row, choice]
            difference = mse - truth[row, oracle]
            result = counts[method]
            result["frames"] += int(step.sum())
            result["wrong"] += int((difference > ERR_TOL).sum())
            result["early"] += int((step < len(bits)).sum())
            result["mse"] += float(mse.sum())
            result["regret"] += float(difference.sum())
    return scores if cuts is None else counts


def evidence(cfg, order, records, model, cutoffs):
    training, calibration, testing = order
    eligible = [p for p in testing if records[p].get("windows")]
    window_count = sum(records[p]["windows"] for p in eligible)
    frames = cfg["window_frames"] - cfg["prefix_frames"]
    calibration_windows = sum(records[p].get("windows", 0) for p in calibration)
    pilot_reads = frames * calibration_windows
    full_reads = frames * window_count
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    boot = rng.integers(len(eligible), size=(cfg["bootstrap_repetitions"], len(eligible)))

    def interval(draws):
        return np.quantile(draws, [0.025, 0.975]).tolist()

    outcomes = {}
    means = {}
    for method in METHODS:
        rows = [records[p]["outcomes"][method] for p in eligible]
        reads, mse, regret = np.array([[row[k] / records[p]["windows"] for row, p in zip(rows, eligible)]
                                      for k in ("frames", "mse", "regret")])
        means[method] = (reads, mse)
        total = sum(row["frames"] for row in rows)
        spends_calibration = method not in ("fixed", "full")
        charge = pilot_reads if spends_calibration else 0
        served_calibration_reads = 0 if method == "fixed" else pilot_reads
        paid_saving = full_reads - total
        fleet_baseline = full_reads + pilot_reads
        test_window_mean = total / window_count
        outcomes[method] = dict(
            test_frames=total, mean_test_frames=float(reads.mean()), test_frame_saving=float(1 - reads.mean() / frames),
            test_frame_saving_ci=interval(1 - reads[boot].mean(axis=1) / frames),
            test_wrong_people=sum(row["wrong"] > 0 for row in rows),
            test_wrong_windows=sum(row["wrong"] for row in rows),
            test_early_windows=sum(row["early"] for row in rows), test_mean_mse=float(mse.mean()),
            test_mean_regret=float(regret.mean()), pilot_frames=charge,
            served_calibration_frames=served_calibration_reads,
            served_fleet_saving=1 - (total + served_calibration_reads) / fleet_baseline,
            extra_pilot_saving=(paid_saving - charge) / full_reads,
            break_even_test_windows=(math.ceil(charge / (frames - test_window_mean))
                                     if spends_calibration and test_window_mean < frames else None))
    direct, direct_mse = means["buffered"]
    band, _ = means["buffered_band"]
    _, fixed_mse = means["fixed"]
    band_saving = float(1 - direct.mean() / band.mean()) if band.mean() else 0.
    band_draws = band[boot].mean(axis=1)
    paired_ratios = np.divide(direct[boot].mean(axis=1), band_draws,
                              out=np.ones_like(band_draws), where=band_draws > 0)
    band_ci = interval(1 - paired_ratios)
    fixed_saving = float(1 - direct_mse.mean() / fixed_mse.mean())
    fixed_ci = interval(1 - direct_mse[boot].mean(axis=1) / fixed_mse[boot].mean(axis=1))
    primary = outcomes["buffered"]
    criteria = dict(
        usable_people=len(eligible) >= cfg["minimum_test_people"],
        fleet_saving=primary["served_fleet_saving"] >= cfg["minimum_fleet_saving"],
        positive_test_saving=primary["test_frame_saving_ci"][0] > 0.,
        error_rate=primary["test_wrong_people"] / len(eligible) <= cfg["alpha"],
        matched_band_saving=band_saving >= cfg["minimum_saving_over_band"] and band_ci[0] > 0.)
    return dict(
        domain="WISDM raw phone accelerometer", archive_sha256=cfg["archive_sha256"],
        training_people=training, calibration_people=calibration, test_people=testing,
        eligible_test_people=len(eligible), calibration_windows=calibration_windows, test_windows=window_count,
        cutoff_rank=math.ceil((sum("scores" in records[p] for p in calibration) + 1) * (1 - cfg["alpha"])),
        cutoffs={m: (v if np.isfinite(v) else None) for m, v in cutoffs.items()},
        fixed_model=MODELS[model["fixed"]], training_mse=dict(zip(MODELS, model["training_mse"].tolist())),
        outcomes=outcomes, buffered_saving_over_band=band_saving, buffered_saving_over_band_ci=band_ci,
        buffered_mse_saving_over_fixed=fixed_saving, buffered_mse_saving_over_fixed_ci=fixed_ci,
        fixed_comparison_met=fixed_saving >= cfg["minimum_mse_saving_over_fixed"] and fixed_ci[0] > 0.,
        primary_criteria=criteria, primary_criterion_met=all(criteria.values()), participants=records)


def run(cfg):
    keys = np.arange(cfg["first_participant"], cfg["last_participant"] + 1)
    keys = np.random.default_rng(cfg["split_seed"]).permutation(keys).tolist()
    ntrain = cfg["training_people"]
    ncal = ntrain + cfg["calibration_people"]
    order = keys[:ntrain], keys[ntrain:ncal], keys[ncal:]
    records = {}
    with raw_archive(input_archive(cfg)) as archive:
        training = []
        for person in order[0]:
            data, counts = participant(archive, person, cfg)
            records[person] = dict(split="train", **counts)
            if len(data):
                training.append(data)
        model = fit(training, cfg)
        readout = graph(cfg, model["moment"])
        for person in order[1]:
            data, counts = participant(archive, person, cfg)
            records[person] = dict(split="calibration", **counts)
            if len(data):
                records[person]["scores"] = score(data, cfg, model, readout)
        cutoffs = {m: split_rank([records[p]["scores"][m] for p in order[1] if "scores" in records[p]], cfg["alpha"])
                   for m in METHODS[:4]}
        assert cutoffs["buffered"] <= cutoffs["buffered_band"]
        assert cutoffs["chronological"] <= cutoffs["chronological_band"]
        print("Locked calibration thresholds", cutoffs, flush=True)
        for person in order[2]:
            data, counts = participant(archive, person, cfg)
            records[person] = dict(split="test", **counts)
            if len(data):
                records[person]["outcomes"] = score(data, cfg, model, readout, cutoffs)
    result = evidence(cfg, order, records, model, cutoffs)
    serial = dict(ridge=[{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in item.items()}
                         for item in model["ridge"]],
                  residual_mean=model["residual_mean"].tolist(), moment=model["moment"].tolist())
    for name, payload in (("native_wisdm.json", result), ("native_wisdm_fit.json", serial)):
        (OUT / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    report(result)


def report(result):
    for key in ("eligible_test_people", "calibration_windows", "test_windows", "fixed_model",
                "buffered_saving_over_band", "buffered_saving_over_band_ci",
                "buffered_mse_saving_over_fixed", "buffered_mse_saving_over_fixed_ci",
                "primary_criteria", "primary_criterion_met"):
        print(key, result[key])
    for name, outcome in result["outcomes"].items():
        print(name, outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "stats"))
    options = parser.parse_args()
    if options.action == "run":
        run(json.loads(CONFIG.read_text()))
    else:
        report(json.loads((OUT / "native_wisdm.json").read_text()))
