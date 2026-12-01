"""Select an already issued forecast using a hard budget of NDBC scout readings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd


ROOT = Path("data/packet_value/ndbc")
RESULTS = Path("results/icml")
LOCK = Path("configs/icml/ndbc_lock.json")
SOURCE = "https://www.ndbc.noaa.gov/data/historical/stdmet/"
REGIONS = {
    "new_england": ("44008", "44013", ("44007", "44027")),
    "western_atlantic": ("41002", "41010", ("41001", "41025")),
    "gulf": ("42001", "42002", ("42019", "42020")),
    "pacific_northwest": ("46005", "46029", ("46041", "46050")),
    "california": ("46013", "46026", ("46011", "46025")),
    "alaska": ("46001", "46075", ("46076", "46082")),
    "central_pacific": ("51001", "51004", ("51000", "51002")),
    "great_lakes": ("45002", "45005", ("45001", "45007")),
}
YEARS = {"training": (2018, 2019, 2020), "pilot": (2021,), "test": (2023, 2024)}
COLUMNS = ("WSPD", "PRES", "ATMP")
SUBSETS = np.asarray(list(combinations(range(6), 3)))
CONTROLS = ("score", "fixed", "latest")
POLICIES = ("decision", *CONTROLS, "free", "global", "full", "scout_summary", "scout_winner")


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def records(phase):
    index = tuple(YEARS).index(phase)
    for region, stations in REGIONS.items():
        selected = stations[index]
        for station, year in product((selected,) if isinstance(selected, str) else selected, YEARS[phase]):
            yield region, station, year


def fetch(key):
    _, station, year = key
    name = f"{station}h{year}.txt.gz"
    path = ROOT / name
    if path.exists():
        return path
    for attempt in range(4):
        try:
            with urlopen(SOURCE + name, timeout=40) as response:
                raw = response.read()
            gzip.decompress(raw)
            temporary = path.with_suffix(".part")
            temporary.write_bytes(raw)
            temporary.replace(path)
            return path
        except (OSError, URLError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def episodes(key, path):
    region, station, year = key
    raw = path.read_bytes()
    with gzip.open(path, "rt", encoding="ascii") as stream:
        columns = stream.readline().split()
        columns[:5] = ("year", "month", "day", "hour", "minute")
        frame = pd.read_csv(stream, sep=r"\s+", comment="#", names=columns, na_values="MM")
    stamp = pd.to_datetime(frame[columns[:5]], utc=True)
    in_year = stamp.dt.year.eq(year)
    n_adjacent_year = int((~in_year).sum())
    frame = frame.loc[in_year].copy()
    stamp = stamp.loc[in_year]
    frame["minute_of_archive"] = stamp.astype("datetime64[ns, UTC]").astype("int64") // (60 * 10**9)
    frame["bucket"] = stamp.dt.floor("h")
    hourly = frame.sort_values("minute_of_archive", kind="stable").drop_duplicates("bucket", keep="last")
    index = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left", tz="UTC")
    hourly = hourly.set_index("bucket").reindex(index)
    values = hourly[list(COLUMNS)].to_numpy(dtype=float).reshape(-1, 8, 3)
    minute_steps = np.diff(hourly["minute_of_archive"].to_numpy().reshape(-1, 8), axis=1)
    in_range = np.all((values >= [0, 850, -80]) & (values <= [100, 1100, 65]), axis=(1, 2))
    no_sentinel = np.all(values[:, :, 0] != 99.0, axis=1)
    complete = in_range & no_sentinel & np.all((minute_steps >= 30) & (minute_steps <= 90), axis=1)
    normalized = (values[complete] - [8, 1013, 15]) / [5, 8, 4]
    origin = index[2::8][complete]
    prefix = normalized[:, :3]
    anchor = prefix[:, -1]
    angles = 2 * np.pi * np.column_stack([origin.hour / 24, (origin.dayofyear - 1) / 365.25])
    features = np.column_stack([anchor, (prefix[:, :2] - anchor[:, None]).reshape(-1, 6),
                                np.sin(angles), np.cos(angles)])
    keys = pd.DataFrame({"region": region, "station": station, "year": year, "origin": origin})
    sources = {
        "region": region, "station": station, "year": year, "sha256": sha256(raw),
        "gzip_bytes": len(raw), "rows": len(frame), "excluded_outside_year": n_adjacent_year,
        "hours_present": int(hourly["minute_of_archive"].notna().sum()),
        "possible": len(values), "episodes": len(keys),
    }
    return keys, features, anchor, normalized[:, 3:].reshape(-1, 15), sources


def read(phase, download=False):
    keys = list(records(phase))
    if download:
        ROOT.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            paths = list(pool.map(fetch, keys))
    else:
        paths = [ROOT / f"{station}h{year}.txt.gz" for _, station, year in keys]
    tables, features, anchors, targets, sources = zip(*(episodes(key, path) for key, path in zip(keys, paths)))
    keys = pd.concat(tables, ignore_index=True)
    sources = pd.DataFrame(sources)
    if keys.empty:
        raise ValueError(f"No complete episodes for phase {phase}")
    return keys, np.concatenate(features), np.concatenate(anchors), np.concatenate(targets), sources


def forecasts(features, anchor, model):
    design = (features - model["feature_mean"]) / model["feature_std"]
    naive = np.tile(anchor, (1, 5))
    fitted = naive + np.asarray(model["intercept"]) + design @ np.asarray(model["slope"])
    return naive, fitted


def fit_forecast(features, anchor, target):
    mu = features.mean(axis=0)
    std = features.std(axis=0)
    design = (features - mu) / std
    deviations = target - np.tile(anchor, (1, 5))
    n, p = design.shape
    penalty = (0.01 * n) * np.eye(p)
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ deviations)
    return {"feature_mean": mu.tolist(), "feature_std": std.tolist(),
            "intercept": deviations.mean(axis=0).tolist(), "slope": coef.tolist()}


def gap(contrast, midpoint, target):
    return np.einsum("ij,ij->i", contrast, target - midpoint)


def acquisition(c, residual, covariance):
    updates, explained = [], []
    for subset in SUBSETS:
        beta = np.linalg.solve(covariance[np.ix_(subset, subset)], covariance[subset]) @ c.T
        updates.append(np.einsum("ji,ij->i", beta, residual[:, subset]))
        explained.append(np.einsum("ij,ji->i", c @ covariance[:, subset], beta))
    return np.column_stack(updates), np.column_stack(explained)


def regret(target, choice):
    return np.where((target > 0) != choice, np.abs(target), 0.0)


def grouped(frame, fields):
    return (frame.groupby(["region", "station", "year"], sort=True)[fields].mean()
            .groupby(level=["region", "station"]).mean().groupby(level="region").mean())


def evaluated(data, lock):
    keys, features, anchor, target, _ = data
    naive, ridge = forecasts(features, anchor, lock["forecast"])
    midpoint = (naive + ridge) / 2
    delta = 2 * (ridge - naive)
    a = delta.copy() / 6
    a[:, 6:] = 0
    b = delta.copy() / 9
    b[:, :6] = 0
    mu = np.asarray(lock["residual_mean"])
    covariance = np.asarray(lock["residual_covariance"])
    residual = target - ridge - mu
    empty_a = gap(a, midpoint, ridge + mu)
    empty_b = gap(b, midpoint, ridge + mu)
    actual_a = gap(a, midpoint, target)
    actual_b = gap(b, midpoint, target)
    audit_update, audit_value = acquisition(a, residual, covariance)
    deployment_update, deployment_value = acquisition(b, residual, covariance)
    pred_a = empty_a[:, None] + audit_update
    pred_b = empty_b[:, None] + deployment_update

    covariance_scout = covariance[:6, :6]
    cross_a = a @ covariance[:, :6]
    cross_b = b @ covariance[:, :6]
    cout_a = np.linalg.solve(covariance_scout, cross_a.T).T
    cout_b = np.linalg.solve(covariance_scout, cross_b.T).T
    full_a = np.einsum("ij,ij->i", cross_a, cout_a)
    full_b = np.einsum("ij,ij->i", cross_b, cout_b)
    alignment = np.abs(np.einsum("ij,ij->i", cross_a, cout_b)) / np.sqrt(full_a * full_b)
    full_b_pred = empty_b + np.einsum("ij,ij->i", cout_b, residual[:, :6])

    current = audit_value.argmax(axis=1)
    summary_coeff = np.zeros(len(current))
    summary_share = np.zeros(len(current))
    for i, subset in enumerate(SUBSETS):
        selected = current == i
        scout_cross = cross_a[selected][:, subset]
        future_cross = cross_b[selected][:, subset]
        covariance_subset = covariance_scout[np.ix_(subset, subset)]
        cross = np.einsum("ij,ji->i", future_cross, np.linalg.solve(covariance_subset, scout_cross.T))
        summary_coeff[selected] = cross / audit_value[selected, i]
        summary_share[selected] = cross ** 2 / (audit_value[selected, i] * deployment_value[selected, i])
    future = deployment_value.argmax(axis=1)
    latest = len(SUBSETS) - 1
    index = np.arange(len(keys))
    scores = keys.copy()
    for name, value in {
        "true_a": actual_a, "true_b": actual_b, "free": empty_b, "full": full_b_pred,
        "best_b_subset": future, "best_a_subset": current, "alignment": alignment,
        "b_share_from_score": deployment_value[index, current] / full_b,
        "b_share_from_decision": deployment_value[index, future] / full_b,
        "a_share_from_score": audit_value[index, current] / full_a,
    }.items():
        scores[name] = value
    for name, col in [("decision", future), ("score", current), ("latest", latest)]:
        scores[name] = pred_b[index, col]
        scores[f"a_{name}"] = pred_a[index, col]
    scores["scout_winner"] = scores["a_score"]
    scores["scout_summary"] = empty_b + summary_coeff * (scores["a_score"] - empty_a)
    scores["scout_summary_share"] = summary_share
    return scores, pred_a, pred_b


def fit(download):
    training, pilot = (read(phase, download) for phase in ("training", "pilot"))
    model = fit_forecast(*training[1:4])
    fitted = forecasts(pilot[1], pilot[2], model)[1]
    residual = pilot[3] - fitted
    covariance = np.cov(residual, rowvar=False, ddof=0)
    covariance += 1e-6 * covariance.diagonal().mean() * np.eye(15)
    lock = {"scoring_code_sha256": sha256(Path(__file__).read_bytes()),
            "forecast": model, "residual_mean": residual.mean(axis=0).tolist(),
            "residual_covariance": covariance.tolist()}
    scores, _, estimates = evaluated(pilot, lock)
    fixed = pd.DataFrame(regret(scores["true_b"].to_numpy()[:, None], estimates > 0))
    fields = ["region", "station", "year"]
    fixed[fields] = scores[fields]
    subset_losses = grouped(fixed, list(range(len(SUBSETS)))).mean()
    lock["fixed_subset_index"] = int(subset_losses.to_numpy().argmin())
    scores["fixed"] = estimates[:, lock["fixed_subset_index"]]
    costs = [regret(scores["true_b"], np.repeat(choice, len(scores))) for choice in (False, True)]
    scores["constant_persistence"], scores["constant_ridge"] = costs
    constant_losses = grouped(scores, ["constant_persistence", "constant_ridge"]).mean()
    lock["global_ridge"] = bool(constant_losses.iloc[1] < constant_losses.iloc[0])
    for name in ("decision", *CONTROLS):
        scores[name] = regret(scores["true_b"], scores[name] > 0)
    losses = grouped(scores, ["decision", *CONTROLS]).mean().to_dict()
    lock["strongest_control"] = min(CONTROLS, key=losses.__getitem__)
    lock["pilot_same_budget_regret"] = losses
    lock["pilot_fixed_subset_regret"] = {str(i): value for i, value in subset_losses.items()}
    lock["pilot_constant_regret"] = constant_losses.to_dict()
    lock["sources"] = pd.concat([training[-1].assign(split="training"), pilot[-1].assign(split="pilot")],
                                ignore_index=True).to_dict("records")
    payload = json.dumps(lock, indent=2, allow_nan=False) + "\n"
    LOCK.write_text(payload)
    print(json.dumps({"fit_episodes": len(training[0]), "pilot_episodes": len(pilot[0]),
                      "fixed": SUBSETS[lock["fixed_subset_index"]].tolist(), "reference": lock["strongest_control"],
                      "pilot_regrets": losses, "lock_sha256": sha256(payload.encode())}, indent=2))


def scored_table(scores, pred_a, pred_b, lock):
    fixed = lock["fixed_subset_index"]
    scores["fixed"] = pred_b[:, fixed]
    scores["a_fixed"] = pred_a[:, fixed]
    scores["global"] = 1 if lock["global_ridge"] else -1
    return scores


def summarize(scores, lock):
    score_fields = []
    for name in POLICIES:
        scores[f"regret_{name}"] = regret(scores["true_b"], scores[name] > 0)
        scores[f"correct_{name}"] = (scores["true_b"] > 0) == (scores[name] > 0)
        score_fields.extend([f"regret_{name}", f"correct_{name}"])
        if name not in ("global", "scout_winner"):
            scores[f"sse_{name}"] = (scores[name] - scores["true_b"]) ** 2
            score_fields.append(f"sse_{name}")
        if name in ("decision", *CONTROLS):
            scores[f"scout_sse_{name}"] = (scores[f"a_{name}"] - scores["true_a"]) ** 2
            score_fields.append(f"scout_sse_{name}")
    scores["overlap"] = scores["best_a_subset"] == scores["best_b_subset"]
    scores["actual_ridge_winner"] = scores["true_b"] > 0
    fields = ["overlap", "actual_ridge_winner", "alignment", "a_share_from_score",
              "b_share_from_score", "b_share_from_decision", "scout_summary_share", *score_fields]
    groups = grouped(scores, fields)
    overall = groups.mean()
    reference = lock["strongest_control"]
    differences = groups["regret_decision"] - groups[f"regret_{reference}"]
    n = len(differences)
    rng = np.random.default_rng(71209)
    draws = rng.integers(n, size=(50_000, n))
    raw = differences.to_numpy()
    bootstrap = raw[draws].mean(axis=1)
    null = np.asarray(list(product((-1, 1), repeat=n))) @ raw / n
    outputs = {
        name: {"regret": overall[f"regret_{name}"], "fraction_correct": overall[f"correct_{name}"]}
        for name in POLICIES
    }
    for name, output in outputs.items():
        if f"sse_{name}" in overall:
            output["deployment_rmse"] = np.sqrt(overall[f"sse_{name}"])
        if f"scout_sse_{name}" in overall:
            output["scout_rmse"] = np.sqrt(overall[f"scout_sse_{name}"])
    result = {
        "episodes": len(scores), "archive_years": len(scores[["station", "year"]].drop_duplicates()),
        "sites": scores.station.nunique(), "regions": len(groups),
        "strongest_control": reference, "regret_difference": differences.mean(),
        "regret_ratio": overall["regret_decision"] / overall[f"regret_{reference}"],
        "regional_differences": differences.to_dict(),
        "regional_bootstrap_interval": np.quantile(bootstrap, (0.025, 0.975)).tolist(),
        "paired_sign_enumeration": float(np.mean(np.abs(null) >= np.abs(differences.mean()) - 1e-14)),
        "ridge_winner_frequency": overall["actual_ridge_winner"],
        "scout_and_deployment_same_subset_frequency": overall["overlap"],
        "alignment": overall["alignment"],
        "scout_projection_share_of_score_rule": overall["a_share_from_score"],
        "score_summary_fraction_of_selected_deployment_variance": overall["scout_summary_share"],
        "deployment_projection_share_of_score_rule": overall["b_share_from_score"],
        "deployment_projection_share_of_decision_rule": overall["b_share_from_decision"],
        "outcomes": outputs,
    }
    (RESULTS / "ndbc_deployment.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    groups.to_csv(RESULTS / "ndbc_deployment_regions.csv")
    print(json.dumps(result, indent=2, allow_nan=False))


def test(download):
    lock = json.loads(LOCK.read_text())
    if lock["scoring_code_sha256"] != sha256(Path(__file__).read_bytes()):
        raise ValueError("Scoring code does not match the pilot lock")
    data = read("test", download)
    scores = scored_table(*evaluated(data, lock), lock)
    scores.to_csv(RESULTS / "ndbc_deployment_episodes.csv.gz", index=False,
                  compression={"method": "gzip", "mtime": 0})
    data[-1].to_csv(RESULTS / "ndbc_deployment_sources.csv", index=False)
    summarize(scores, lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "test", "stats"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.phase == "fit":
        fit(args.download)
    elif args.phase == "test":
        test(args.download)
    else:
        scores = pd.read_csv(RESULTS / "ndbc_deployment_episodes.csv.gz",
                             dtype={"station": str}, float_precision="round_trip")
        summarize(scores, json.loads(LOCK.read_text()))


if __name__ == "__main__":
    main()
