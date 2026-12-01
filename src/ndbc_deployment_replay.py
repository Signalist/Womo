"""Rebuild the NDBC fit and all held-out decisions from raw times and squared losses."""

from datetime import datetime, timedelta, timezone
import gzip
from itertools import combinations
import json
import math

import numpy as np
import pandas as pd

from ndbc_deployment import LOCK, RESULTS, ROOT, records, sha256


def read_archive(path, year):
    hour_records = {}
    with gzip.open(path, "rt", encoding="ascii") as stream:
        header = stream.readline().split()
        columns = [header.index(name) for name in ("WSPD", "PRES", "ATMP")]
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            tokens = line.split()
            stamp = datetime(*map(int, tokens[:5]), tzinfo=timezone.utc)
            if stamp.year != year:
                continue
            slot = stamp.replace(minute=0)
            if slot not in hour_records or stamp >= hour_records[slot][0]:
                values = [math.nan if tokens[i] == "MM" else float(tokens[i]) for i in columns]
                hour_records[slot] = stamp, values

    jan1 = datetime(year, 1, 1, tzinfo=timezone.utc)
    days = (datetime(year + 1, 1, 1, tzinfo=timezone.utc) - jan1).days
    for index in range(3 * days):
        start = jan1 + timedelta(hours=8 * index)
        moments = [hour_records.get(start + timedelta(hours=i)) for i in range(8)]
        if any(item is None for item in moments):
            continue
        stamps, values = zip(*moments)
        delays = [(second - first).total_seconds() / 60 for first, second in zip(stamps, stamps[1:])]
        if not all(30 <= delay <= 90 for delay in delays):
            continue
        if not all(0 <= ws <= 100 and ws != 99 and 850 <= p <= 1100 and -80 <= a <= 65 for ws, p, a in values):
            continue
        sequence = (np.asarray(values) - [8, 1013, 15]) / [5, 8, 4]
        origin = start + timedelta(hours=2)
        clock = math.tau * origin.hour / 24
        season = math.tau * (origin.timetuple().tm_yday - 1) / 365.25
        vector = np.concatenate([sequence[2], sequence[0] - sequence[2], sequence[1] - sequence[2],
                                 [math.sin(clock), math.sin(season), math.cos(clock), math.cos(season)]])
        yield origin, sequence[2], vector, sequence[3:].ravel()


def raw(phase, sources):
    rows = []
    for region, station, year in records(phase):
        path = ROOT / f"{station}h{year}.txt.gz"
        pin = sources[(station, year)]
        assert sha256(path.read_bytes()) == pin["sha256"], path
        batches = list(read_archive(path, year))
        assert len(batches) == pin["episodes"], path
        rows.extend((region, station, year, *row) for row in batches)
    groups, stations, years, dates, anchor, features, targets = zip(*rows)
    key = pd.DataFrame({"region": groups, "station": stations, "year": years, "origin": pd.to_datetime(dates)})
    return key, np.stack(anchor), np.stack(features), np.stack(targets)


def fit(training):
    _, anchor, features, target = training
    center = np.mean(features, axis=0)
    spread = np.std(features, axis=0)
    X = (features - center) / spread
    Y = target - np.tile(anchor, (1, 5))
    intercept = Y.mean(axis=0)
    n, p = X.shape
    augmented_X = np.concatenate([X, math.sqrt(n * 0.01) * np.eye(p)])
    augmented_Y = np.concatenate([Y - intercept, np.zeros((p, Y.shape[1]))])
    coefficients = np.linalg.lstsq(augmented_X, augmented_Y, rcond=None)[0]
    return center, spread, intercept, coefficients


def predict(data, fitted):
    _, anchor, features, target = data
    center, spread, intercept, coefficients = fitted
    persistence = np.tile(anchor, (1, 5))
    ridge = persistence + intercept + ((features - center) / spread) @ coefficients
    return persistence, ridge


def direct_loss_difference(z, persistence, ridge, leads):
    return (((z[:, leads] - persistence[:, leads]) ** 2
             - (z[:, leads] - ridge[:, leads]) ** 2).mean(axis=1))


def all_subsets(data, fitted, mean, covariance):
    _, _, _, target = data
    persistence, ridge = predict(data, fitted)
    delta = 2 * (ridge - persistence)
    initial = ridge + mean
    slices = (slice(0, 6), slice(6, 15))
    gap = np.column_stack([direct_loss_difference(target, persistence, ridge, s) for s in slices])
    estimates, variances = [], []
    for subset in combinations(range(6), 3):
        sub = list(subset)
        factor = np.linalg.cholesky(covariance[np.ix_(sub, sub)])
        W = np.linalg.solve(factor, covariance[sub])
        reconstructed = initial + np.linalg.solve(factor, (target - initial)[:, sub].T).T @ W
        posterior = covariance - W.T @ W
        estimates.append(np.column_stack([direct_loss_difference(reconstructed, persistence, ridge, s)
                                          for s in slices]))
        variances.append(np.column_stack([np.sum((delta[:, s] @ posterior[s, s]) * delta[:, s], axis=1)
                                          for s in slices]))
    return gap, np.stack(estimates, axis=1), np.stack(variances, axis=1)


def weighted(key, values):
    rows = key[["region", "station", "year"]].copy()
    cols = list(range(values.shape[1]))
    rows[cols] = values
    regional = []
    for _, r in rows.groupby("region"):
        stations = []
        for _, s in r.groupby("station"):
            years = [y[cols].to_numpy().mean(axis=0) for _, y in s.groupby("year")]
            stations.append(np.mean(years, axis=0))
        regional.append(np.mean(stations, axis=0))
    return np.mean(regional, axis=0)


def main():
    locked = json.loads(LOCK.read_text())
    sources = {(row["station"], row["year"]): row for row in locked["sources"]}
    sources.update({(row["station"], row["year"]): row for row in
                    pd.read_csv(RESULTS / "ndbc_deployment_sources.csv", dtype={"station": str}).to_dict("records")})
    training, pilot, test = [raw(phase, sources) for phase in ("training", "pilot", "test")]
    fitted = fit(training)
    fields = ("feature_mean", "feature_std", "intercept", "slope")
    fit_diff = max(np.max(np.abs(value - np.asarray(locked["forecast"][field])))
                   for field, value in zip(fields, fitted))
    residual = pilot[-1] - predict(pilot, fitted)[1]
    mu = np.sum(residual, axis=0) / len(residual)
    spread = residual - mu
    cov = spread.T @ spread / len(residual)
    cov += 1e-6 * np.trace(cov) / len(mu) * np.eye(len(mu))
    covariance_diff = np.max(np.abs(cov - locked["residual_covariance"]))

    pilot_gap, pilot_pred, pilot_var = all_subsets(pilot, fitted, mu, cov)
    pilot_correct = (pilot_gap[:, [1]] > 0) == (pilot_pred[:, :, 1] > 0)
    pilot_losses = np.where(pilot_correct, 0, np.abs(pilot_gap[:, [1]]))
    fixed = int(weighted(pilot[0], pilot_losses).argmin())
    rows = np.arange(len(pilot_gap))
    candidates = pilot_losses[rows[:, None],
                              np.column_stack([pilot_var[:, :, 0].argmin(axis=1),
                                               np.repeat(fixed, len(rows)), np.repeat(19, len(rows))])]
    control = ("score", "fixed", "latest")[weighted(pilot[0], candidates).argmin()]
    assert fixed == locked["fixed_subset_index"] and control == locked["strongest_control"]

    true, predicted, variance = all_subsets(test, fitted, mu, cov)
    key = test[0]
    stored = pd.read_csv(RESULTS / "ndbc_deployment_episodes.csv.gz",
                         dtype={"station": str}, parse_dates=["origin"], float_precision="round_trip")
    pd.testing.assert_frame_equal(key, stored[key.columns])
    score, decision = variance.argmin(axis=1).T
    np.testing.assert_array_equal(score, stored["best_a_subset"])
    np.testing.assert_array_equal(decision, stored["best_b_subset"])
    rows = np.arange(len(test[0]))
    errors = {}
    for name, mask in (("score", score), ("decision", decision), ("fixed", fixed), ("latest", 19)):
        errors[name] = float(np.max(np.abs(predicted[rows, mask, 1] - stored[name])))
    gap_diff = np.max(np.abs(true - stored[["true_a", "true_b"]].to_numpy()))
    wrong = (predicted[rows[:, None], np.column_stack([decision, score]), 1] > 0) != (true[:, [1]] > 0)
    loss_decision, loss_score = weighted(key, np.where(wrong, np.abs(true[:, [1]]), 0))
    reported = json.loads((RESULTS / "ndbc_deployment.json").read_text())

    result = {
        "training_episodes": len(training[0]), "pilot_episodes": len(pilot[0]), "test_episodes": len(key),
        "matched_eligible_subsets": 2 * len(key), "max_forecast_parameter_discrepancy": float(fit_diff),
        "max_calibration_covariance_discrepancy": float(covariance_diff),
        "max_true_score_gap_discrepancy": float(gap_diff), "max_decoded_gap_discrepancy": errors,
        "independent_primary_difference": float(loss_decision - loss_score),
        "primary_difference_discrepancy": float(abs(loss_decision - loss_score - reported["regret_difference"])),
    }
    assert max(fit_diff, covariance_diff, gap_diff, *errors.values()) < 1e-12, result
    assert result["primary_difference_discrepancy"] < 1e-12, result
    (RESULTS / "ndbc_deployment_replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
