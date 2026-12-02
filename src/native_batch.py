"""Calibrate average predicted remainder after batched four-frame reads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
import re
import subprocess
from threading import local
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from native_gain import features, log_features, quadratic, train_gain
from native_regret import quantiles
from native_stop import ERR_TOL, split_rank, system
from native_terminal import first_unsafe_priority
from native_value import scores, traces
from native_wisdm import fit


CONFIG = Path("configs/icml/native_batch.json")
CACHE = Path("cache/icml/native_batch")
RESULT = Path("results/icml/native_batch.json")
ADAPTIVE = ("absolute_batch", "global_learned", "global_risk")
CALIBRATED = ("relative_batch", *ADAPTIVE, "fixed_count")
METHODS = (*CALIBRATED, "full", "no_read")
MEMBER = re.compile(r"(movement/timeseries/(\d{3})_[^/]+_LeftWrist\.txt)$")


def fetch_left_records(checks, bucket, archive):
    """Download only the documented accelerometry records from the public mirror."""
    staging = CACHE / "left"
    staging.mkdir(parents=True, exist_ok=True)
    context = local()

    def fetch(pair):
        key, expected = pair
        path = staging / Path(key).name
        if path.exists() and sha256(path.read_bytes()).hexdigest() == expected:
            return
        if not hasattr(context, "session"):
            context.session = requests.Session()
            retry = Retry(total=4, backoff_factor=.5, status_forcelist=(429, 500, 502, 503, 504))
            context.session.mount("https://", HTTPAdapter(max_retries=retry))
        reply = context.session.get(bucket + key, timeout=(15, 60))
        reply.raise_for_status()
        assert sha256(reply.content).hexdigest() == expected, key
        pending = path.with_suffix(".part")
        pending.write_bytes(reply.content)
        pending.replace(path)

    pairs = sorted(checks.items())
    with ThreadPoolExecutor(max_workers=32) as pool:
        for count, _ in enumerate(pool.map(fetch, pairs), 1):
            if count % 500 == 0:
                print(f"Verified left-wrist records {count}/{len(pairs)}",flush=True)
    pending = archive.with_suffix(".zip.part")
    with ZipFile(pending,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for key,_ in pairs:
            z.write(staging/Path(key).name,arcname=key)
    pending.replace(archive)


def source(cfg):
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = CACHE / "SHA256SUMS.txt"
    if not manifest.exists():
        staged = manifest.with_suffix(".txt.part")
        subprocess.run(["curl","--fail","--location","--retry","2","--max-time","120",
                        "--silent","--show-error","--output",str(staged),cfg["source_manifest_url"]],check=True)
        staged.replace(manifest)
    with manifest.open("rb") as stream:
        assert file_digest(stream,"sha256").hexdigest() == cfg["manifest_sha256"]
    checks = {}
    for line in manifest.read_text().splitlines():
        digest,name = line.split(maxsplit=1)
        key = MEMBER.search(name)
        if key:
            checks[key[1]] = digest
    archive = CACHE / "pads.zip"
    if not archive.exists():
        archive = CACHE / "pads-left.zip"
        if not archive.exists():
            fetch_left_records(checks,cfg["mirror_objects"],archive)
    return archive,checks


def participant(archive, files, checks, cfg):
    block = cfg["window_frames"]
    stride = cfg["stride"]
    windows = []
    raw_rows = invalid_rows = strided_rows = 0
    for path in files:
        data = archive.read(path)
        member = MEMBER.search(path)[1]
        assert sha256(data).hexdigest() == checks[member], member
        frame = pd.read_csv(io.BytesIO(data), header=None, usecols=cfg["acceleration_columns"])
        values = frame.to_numpy(dtype=float)
        raw_rows += len(values)
        values = values[cfg["trim_rows"]:]
        valid = np.isfinite(values).all(axis=1)
        invalid_rows += int((~valid).sum())
        limits = np.r_[0, np.flatnonzero(valid[:-1] != valid[1:]) + 1, len(valid)]
        for start, end in zip(limits, limits[1:]):
            if end == start or not valid[start]:
                continue
            segment = values[start:end:stride]
            strided_rows += len(segment)
            keep = (len(segment) // block) * block
            if keep:
                windows.append(segment[:keep].reshape(-1, block, 3))
    out = np.concatenate(windows) if windows else np.empty((0, block, 3))
    return out, dict(members=len(files), raw_rows=raw_rows, invalid_rows=invalid_rows,
                     strided_rows=strided_rows, retained_rows=len(out)*block, windows=len(out))


def estimate(features_at_floor, model):
    x = log_features(features_at_floor, model["log_scale"])
    return quadratic((x-model["mean"])/model["scale"]) @ model["coefficient"]


def suffix_mean(values):
    return np.r_[np.cumsum(values[::-1])[::-1], 0.] / len(values)


def batch_boundary(real_remaining, predicted_remaining, budget):
    """First unsafe ratio under a strict residual gate, with the all-safe limit."""
    k = int(np.searchsorted(-real_remaining, -budget, side="left"))
    return float(predicted_remaining[k-1]) if k else np.inf


def completed_count(predicted_remaining, limit):
    # At the calibrated tie the boundary is safe even for zero predictions.
    return min(int(np.searchsorted(-predicted_remaining, -limit, side="right")),
               len(predicted_remaining)-1)


def state(data, predictions, cfg, decoder_model, decoder, reference):
    floor = cfg["floor_frames"]
    regret, known, oracle, baselines = traces(data, cfg, decoder_model, decoder)
    x = features(data, known, cfg["prefix_frames"])[:, floor]
    risk = estimate(x, predictions[0])
    possible_gain = np.maximum(estimate(x, predictions[1]), 0.)
    nonnegative_risk = np.maximum(risk, 0.)
    ranked = np.argsort(-nonnegative_risk, kind="stable")
    predicted = suffix_mean(nonnegative_risk[ranked])
    denominator = cfg["regret_fraction"] * possible_gain.mean() + ERR_TOL
    real = suffix_mean(regret[ranked, floor])
    baseline = baselines[reference] - oracle
    budget = cfg["regret_fraction"] * baseline.mean() + ERR_TOL
    return dict(regret=regret, oracle=oracle, ranked=ranked, real=real, absolute=predicted,
                relative=predicted/denominator, budget=float(budget), predicted_budget=float(denominator), raw_risk=risk,
                gaussian_risk=known["current_risk"][:, floor], baseline=baseline)


def calibration_scores(case, floor):
    budget = case["budget"]
    result = {
        "relative_batch": -batch_boundary(case["real"], case["relative"], budget),
        "absolute_batch": -batch_boundary(case["real"], case["absolute"], budget),
        "global_learned": -first_unsafe_priority(case["raw_risk"], case["regret"][:, floor], budget),
        "global_risk": -first_unsafe_priority(case["gaussian_risk"], case["regret"][:, floor], budget),
    }
    result.update(scores(case["regret"], {}, {}, budget))
    return result


def outcome(loss, frames, full, budget):
    return dict(frames=int(frames.sum()), completed=int((frames==full).sum()),
                mean_regret=float(loss.mean()), over_budget=bool(loss.mean()>budget),
                wrong_windows=int((loss>ERR_TOL).sum()))


def evaluate(case, cuts, floor):
    regret = case["regret"]
    full = regret.shape[1]-1
    n = len(regret)
    frames = {}
    for method, key in (("relative_batch", "relative"), ("absolute_batch", "absolute")):
        k = completed_count(case[key], -cuts[method])
        reads = np.full(n, floor)
        reads[case["ranked"][:k]] = full
        frames[method] = reads
    for method, key in (("global_learned", "raw_risk"), ("global_risk", "gaussian_risk")):
        frames[method] = np.where(case[key] >= -cuts[method], full, floor)
    frames.update(fixed_count=np.full(n, min(full, cuts["fixed_count"]), dtype=int),
                  full=np.full(n, full), no_read=np.zeros(n, dtype=int))
    return {name: outcome(case["baseline"] if name=="no_read" else regret[np.arange(n), read],
                          read, full, case["budget"]) for name, read in frames.items()}


def equal_total(case_cache, people, groups, count, floor, full):
    test = [p for p in groups["test"] if p in case_cache]
    key = np.concatenate([case_cache[p][0] for p in test])
    purchased = np.zeros(len(key), dtype=bool)
    purchased[np.argsort(-key, kind="stable")[:count]] = True
    start = 0
    for p in test:
        _, regret = case_cache[p]
        rows = slice(start, start+len(regret))
        flags = purchased[rows]
        loss = np.where(flags, 0., regret)
        frames = np.where(flags, full, floor)
        people[p]["same_total_global"] = outcome(loss, frames, full, people[p]["budget"])
        start += len(regret)


def diagnostic_at_fixed_count(cases, count, floor):
    """Compare truth substitutions after the locked replay at identical total reads."""
    budgets = np.array([case["budget"] for case in cases])
    predicted = np.array([case["predicted_budget"] for case in cases])
    actual_sorted = [suffix_mean(np.sort(case["regret"][:, floor])[::-1]) for case in cases]
    sizes = np.array([len(case["regret"]) for case in cases])
    owner = np.repeat(np.arange(len(cases)), sizes)

    variants = {
        "true_budget_using_learned_regret": ([case["absolute"] for case in cases], budgets, [case["real"] for case in cases]),
        "true_regret_using_learned_budget": (actual_sorted, predicted, actual_sorted),
    }
    result = {}
    for name, (tails, scales, losses) in variants.items():
        change_points = np.concatenate([tail[:-1]/scale for tail,scale in zip(tails,scales)])
        completions = np.argsort(-change_points, kind="stable")[:count]
        per_person = np.bincount(owner[completions], minlength=len(cases))
        incurred = np.array([values[k] for values,k in zip(losses,per_person)])
        result[name] = dict(
            completions=int(per_person.sum()), over_budget_units=int((incurred>budgets).sum()),
            mean_regret=float(incurred.mean()))
    result["predicted_budget_spearman"] = float(spearmanr(predicted,budgets).statistic)
    result["predicted_to_true_budget_quartiles"] = np.quantile(predicted/budgets,[.25,.5,.75]).tolist()
    return result


def summarize(cfg, groups, people, cuts, reference, selected_members):
    eligible = [p for p in groups["test"] if "outcomes" in people[p]]
    windows = {k: sum(people[p]["windows"] for p in g) for k, g in groups.items()}
    max_read = cfg["window_frames"]-cfg["prefix_frames"]
    all_full = max_read*sum(windows.values())
    test_full = max_read*windows["test"]
    calibration_full = max_read*windows["calibration"]
    pilot = all_full-test_full
    oracle = float(np.mean([people[p]["oracle_mse"] for p in eligible]))
    benefit = float(np.mean([people[p]["reference_improvement"] for p in eligible]))
    boot = np.random.default_rng(cfg["bootstrap_seed"]).integers(
        len(eligible),size=(cfg["bootstrap_repetitions"],len(eligible)))
    outcomes, read_means = {}, {}
    for name in METHODS:
        rows = [people[p]["outcomes"][name] for p in eligible]
        unit_reads = np.array([row["frames"]/people[p]["windows"] for row,p in zip(rows,eligible)])
        read_means[name] = unit_reads
        req = sum(r["frames"] for r in rows)
        saved = test_full-req
        loss = float(np.mean([r["mean_regret"] for r in rows]))
        outcomes[name] = dict(
            mean_reads=float(unit_reads.mean()), requests=req,
            test_saving_interval=quantiles(1.-unit_reads[boot].mean(axis=1)/max_read),
            total_completions=sum(r["completed"] for r in rows),
            over_budget_units=sum(r["over_budget"] for r in rows),
            wrong_windows=sum(r["wrong_windows"] for r in rows),
            mean_mse=oracle+loss, mean_regret=loss,
            retained_improvement=1.-loss/benefit if benefit else None,
            all_in_saving=saved/all_full if name!="no_read" else 1.,
            calibration_co_service_saving=saved/(test_full+calibration_full) if name!="no_read" else 1.,
            extra_pilots_saving=(saved-(pilot if name in CALIBRATED else 0))/test_full)
    best = min(ADAPTIVE, key=lambda key: outcomes[key]["mean_reads"])
    main = read_means["relative_batch"]
    main_draw = main[boot].mean(axis=1)
    comparisons = {}
    for name in (*ADAPTIVE,"fixed_count"):
        rival = read_means[name]
        denominator = rival[boot].mean(axis=1)
        relative = np.divide(main_draw,denominator,out=np.ones_like(main_draw),where=denominator>0)
        comparisons[name] = dict(saving=float(1.-main.mean()/rival.mean()) if rival.mean() else 0.,
                                 interval=quantiles(1.-relative))
    primary = outcomes["relative_batch"]
    gates = dict(
        eligible=len(eligible)>=cfg["minimum_test_people"],
        safety=primary["over_budget_units"]/len(eligible)<=cfg["alpha"],
        all_in_saving=primary["all_in_saving"]>=cfg["minimum_all_in_saving"],
        matched_saving=all(comparisons[name]["saving"]>=cfg["minimum_matched_saving"] and
                           comparisons[name]["interval"][0]>0. for name in (best,"fixed_count")))
    diagnostic = [people[p]["same_total_global"] for p in eligible]
    regret_gap = np.array([people[p]["outcomes"]["relative_batch"]["mean_regret"] for p in eligible])
    regret_gap -= np.array([r["mean_regret"] for r in diagnostic])
    matched = dict(
        requests=sum(r["frames"] for r in diagnostic),
        over_budget_units=sum(r["over_budget"] for r in diagnostic),
        mean_regret=float(np.mean([r["mean_regret"] for r in diagnostic])),
        paired_regret_difference=float(regret_gap.mean()),
        paired_regret_interval=quantiles(regret_gap[boot].mean(axis=1)))
    assert matched["requests"] == primary["requests"]
    rank = int(np.ceil((1+sum("scores" in people[p] for p in groups["calibration"]))*(1.-cfg["alpha"])))
    return dict(
        publisher_manifest_sha256=cfg["manifest_sha256"], verified_members=selected_members,
        split=groups, windows=windows, eligible_test_people=len(eligible), reference=reference, calibration_rank=rank,
        cutoffs={k:v if np.isfinite(v) else str(v) for k,v in cuts.items()}, outcomes=outcomes,
        strongest_adaptive=best, comparisons=comparisons, gates=gates, primary_passed=all(gates.values()),
        same_total_global=matched, people=people)


def run(cfg):
    source_path, checks = source(cfg)
    n = cfg["available_people"]
    people = {}
    ids = np.random.default_rng(cfg["split_seed"]).permutation(np.arange(1,n+1)).tolist()
    fit_end = cfg["forecast_people"]
    score_end = fit_end+cfg["priority_people"]
    cal_end = score_end+cfg["calibration_people"]
    groups = dict(forecast=ids[:fit_end],priority=ids[fit_end:score_end],
                  calibration=ids[score_end:cal_end],test=ids[cal_end:])
    floor = cfg["floor_frames"]
    full = cfg["window_frames"]-cfg["prefix_frames"]
    with ZipFile(source_path) as archive:
        files = {p: [] for p in ids}
        have = set()
        for name in sorted(archive.namelist()):
            key = MEMBER.search(name)
            if key:
                files[int(key[2])].append(name)
                assert key[1] not in have
                have.add(key[1])
        assert have == set(checks)
        fit_data = []
        for p in groups["forecast"]:
            data, people[p] = participant(archive, files[p], checks, cfg)
            if len(data):
                fit_data.append(data)
        model = fit(fit_data,cfg)
        decoder = system(model["moment"],[np.arange(3*stage) for stage in range(full+1)])
        fit_loss = [traces(data,cfg,model,decoder)[-1] for data in fit_data]
        reference = min(("fixed","prefix"),key=lambda k: np.mean([d[k].mean() for d in fit_loss]))
        training_features, outcomes = [], []
        for p in groups["priority"]:
            data, people[p] = participant(archive, files[p], checks, cfg)
            if len(data):
                regret, known, oracle, baselines = traces(data,cfg,model,decoder)
                x = features(data,known,cfg["prefix_frames"])[:,floor:floor+1]
                training_features.append(np.repeat(x,2,axis=1))
                outcomes.append(np.column_stack((regret[:,floor],baselines[reference]-oracle)))
        learning = train_gain(training_features,outcomes,cfg)
        calibrations = {name: [] for name in CALIBRATED}
        for p in groups["calibration"]:
            data, people[p] = participant(archive, files[p], checks, cfg)
            if len(data):
                case = state(data,learning,cfg,model,decoder,reference)
                safeties = calibration_scores(case,floor)
                for name, score in safeties.items():
                    calibrations[name].append(score)
                people[p].update(budget=case["budget"],scores={k:v if np.isfinite(v) else str(v) for k,v in safeties.items()})
        cuts = {k:split_rank(v,cfg["alpha"]) for k,v in calibrations.items()}
        print("Frozen PADS cutoffs",cuts,flush=True)
        case_cache = {}
        diagnostic_cases = []
        for p in groups["test"]:
            data, people[p] = participant(archive, files[p], checks, cfg)
            if len(data):
                case = state(data,learning,cfg,model,decoder,reference)
                people[p].update(budget=case["budget"], oracle_mse=float(case["oracle"].mean()),
                                 reference_improvement=float(case["baseline"].mean()),outcomes=evaluate(case,cuts,floor))
                case_cache[p] = (case["raw_risk"],case["regret"][:,floor])
                diagnostic_cases.append(case)
        count = sum(people[p]["outcomes"]["relative_batch"]["completed"] for p in case_cache)
        equal_total(case_cache,people,groups,count,floor,full)
    result = summarize(cfg,groups,people,cuts,reference,len(have))
    result["post_replay_fixed_count_substitutions"] = diagnostic_at_fixed_count(diagnostic_cases,count,floor)
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    report(result)


def report(result):
    for key in ("eligible_test_people","verified_members","windows","calibration_rank","cutoffs",
                "outcomes","strongest_adaptive","comparisons","gates","primary_passed","same_total_global","post_replay_fixed_count_substitutions"):
        print(key,result[key])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("run","stats"))
    if cli.parse_args().action == "run":
        run(json.loads(CONFIG.read_text()))
    else:
        report(json.loads(RESULT.read_text()))
