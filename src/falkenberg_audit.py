"""Compare measured fixed lidar beams and equivalent complete-read budgets."""

import argparse
import json

import numpy as np
import pandas as pd

from acoustic_audit import seal
from falkenberg_data import (
    ARCHIVE,
    OUT,
    PILOT,
    TEST,
    TRAIN,
    fetch,
    fingerprint,
    histories,
    lookup,
    paired,
)

FIT = OUT / "falkenberg_fit.json"
PILOT_LOCK = OUT / "falkenberg_pilot.json"
COMPLETE_RULES = ("chronological", "sorted", "largest")
DRAWS = 32768


def save_coverage(stage, coverage):
    pd.DataFrame.from_dict(coverage, orient="index").rename_axis("day").to_csv(
        OUT / f"falkenberg_{stage}_sources.csv"
    )


def fit():
    series, coverage = lookup(TRAIN, coordinates=True)
    pairs = [histories(series, start) for start in sorted(series)]
    x, targets = map(np.array, zip(*(pair for pair in pairs if pair is not None)))
    targets = (targets - x[:, None, -3:]).reshape(len(x), 6)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.maximum(scale, 1e-8)
    inputs = (x - center) / scale
    coefficient = np.linalg.solve(
        inputs.T @ inputs / len(x) + 0.01 * np.eye(inputs.shape[1]),
        inputs.T @ targets / len(x),
    )
    seal(
        FIT,
        dict(
            center=center.tolist(),
            scale=scale.tolist(),
            coefficient=coefficient.tolist(),
            intercept=targets.mean(axis=0).tolist(),
            windows=len(x),
        ),
    )
    save_coverage("fit", coverage)
    print("Training samples:", len(x))


def forecast():
    model = {k: np.asarray(v) for k, v in json.loads(FIT.read_text()).items()}

    def predict(x):
        return (
            model["intercept"]
            + ((x - model["center"]) / model["scale"]) @ model["coefficient"]
        )

    return predict


def estimate_covariance(rows):
    residual, beam = [
        np.array([row[key] for row in rows]) for key in ["residual", "radial"]
    ]
    joint = np.column_stack([residual, beam])
    return joint.mean(axis=0), np.cov(joint, rowvar=False, ddof=0)


def scalar_forecasts(records, center, covariance):
    contrast = np.array([row["contrast"] for row in records])
    observed = np.array([row["radial"] for row in records]) - center[6:]
    baseline = contrast @ center[:6]
    options, explained = [], []
    for idx in ([0, 3], [1, 4], [2, 5], np.arange(6)):
        selected = np.asarray(idx) + 6
        design = covariance[np.ix_(selected, selected)]
        penalty = max(1e-12, 0.001 * np.diag(design).mean())
        regressor = np.linalg.solve(
            design + penalty * np.eye(len(idx)), covariance[selected, :6]
        )
        weights = contrast @ regressor.T
        options.append((weights * observed[:, idx]).sum(1))
        explained.append(np.einsum("ij,jk,ik->i", weights, design, weights))
    preferred = np.argmax(explained[:3], axis=0)
    selected = np.array(options)[preferred, np.arange(len(preferred))]
    columns = {
        k: [row[k] for row in records] for k in ("day", "start", "drift", "count")
    }
    columns.update(
        dense=[row["dense_gap"] for row in records],
        displacement=np.linalg.norm(
            np.stack([r["residual"] - r["lidar"] for r in records]), axis=1
        )
        / np.sqrt(6),
        lidar=np.einsum("ij,ij->i", contrast, [r["lidar"] for r in records]),
        baseline=baseline,
        one=baseline + selected,
        full=baseline + options[-1],
        correction=options[-1],
        leverage=explained[-1],
        beam=preferred,
    )
    return pd.DataFrame(columns)


def score_day(group, draws=DRAWS, seed=47920):
    group = group.iloc[: len(group) // 3 * 3]
    if len(group) == 0:
        return {}
    true_gap = group.dense.mean()
    n = len(group)
    order = np.argsort(group.leverage.to_numpy(), kind="stable")
    correction = group.correction.to_numpy()
    no_read = group.baseline.mean()
    daily = dict(n=n, dense=true_gap)
    numbers = np.random.default_rng([seed, int(group.start.iloc[0])]).integers(
        3, size=(n // 3, draws)
    )

    def populate(name, estimate, mean, variance=0.0):
        error = np.mean((estimate > 0) != (true_gap > 0))
        bias = mean - true_gap
        daily.update(
            {
                name + "_regret": abs(true_gap) * error,
                name + "_wrong": error,
                name + "_bias": bias,
                name + "_mse": variance + bias**2,
            }
        )

    for name, ix in [("chronological", np.arange(n)), ("sorted", order)]:
        triples = correction[ix].reshape(-1, 3)
        estimate = no_read + triples[np.arange(n // 3)[:, None], numbers].mean(0)
        populate(
            name,
            estimate,
            no_read + triples.mean(),
            triples.var(1).sum() / len(triples) ** 2,
        )

    top = no_read + correction[order[-n // 3 :]].sum() / n
    populate("largest", top, top)
    for name in ("one", "baseline", "full", "lidar"):
        score = group[name].mean()
        populate(name, score, score)
    return daily


def days(rows, draws=DRAWS, seed=47920):
    results = []
    for day, group in rows.groupby("day", sort=True):
        summary = score_day(group, draws=draws, seed=seed)
        if summary:
            results.append(dict(day=day, **summary))
    return pd.DataFrame(results)


def pilot():
    series, coverage = lookup(PILOT)
    data, coverage = paired(series, coverage, forecast())
    if not data:
        raise ValueError("Pilot has no matched windows")
    center, covariance = estimate_covariance(data)
    windows = scalar_forecasts(data, center, covariance)
    daily = days(windows)
    if len(daily) < 2:
        raise ValueError(f"Fewer than two usable pilot days: {len(daily)}")
    loss = {rule: daily[rule + "_regret"].mean() for rule in COMPLETE_RULES}
    best = min(COMPLETE_RULES, key=loss.get)
    seal(
        PILOT_LOCK,
        dict(
            fit_sha=fingerprint(FIT.read_bytes()),
            archive_sha=fingerprint(ARCHIVE.read_bytes()),
            best_complete=best,
            fixed_ridge=bool(daily.dense.mean() > 0),
            center=center.tolist(),
            covariance=covariance.tolist(),
            days=len(daily),
            windows=len(windows),
            complete_regret=loss,
        ),
    )
    save_coverage("pilot", coverage)
    windows.to_csv(OUT / "falkenberg_pilot_windows.csv", index=False)
    print("Pilot daily arms:", loss, "locked:", best)


def stats():
    daily = pd.read_csv(OUT / "falkenberg_test_days.csv")
    windows = pd.read_csv(OUT / "falkenberg_test_windows.csv")
    lock = json.loads(PILOT_LOCK.read_text())
    daily["fixed_wrong"] = ((daily.dense > 0) != lock["fixed_ridge"]).astype(float)
    daily["fixed_regret"] = daily.dense.abs() * daily.fixed_wrong
    full_rule = lock["best_complete"]
    improvement = (daily.one_regret - daily[full_rule + "_regret"]).to_numpy()
    n = len(daily)
    rng = np.random.default_rng(47921)
    boot = rng.integers(n, size=(20000, n))
    base = rng.integers(n, size=(20000, (n + 2) // 3))
    block_index = (base[..., None] + np.arange(3)).reshape(20000, -1)[:, :n] % n
    interval = np.quantile(improvement[boot].mean(1), [0.025, 0.975])
    blocks = np.quantile(improvement[block_index].mean(1), [0.025, 0.975])
    report = dict(
        valid_days=n,
        eligible_windows=len(windows),
        scored_windows=int(daily.n.sum()),
        ridge_winner_days=int((daily.dense > 0).sum()),
        complete_rule=full_rule,
        mean_difference=improvement.mean(),
        interval=interval.tolist(),
        three_retained_day_block_interval=blocks.tolist(),
        days_selection_headroom=float(daily.fixed_regret.mean()),
        instrument_vector_rmse=float(np.sqrt(np.mean(windows.displacement**2))),
        maximum_elevation_drift=float(windows.drift.max()),
    )
    (OUT / "falkenberg_primary.json").write_text(json.dumps(report, indent=2) + "\n")
    table = []
    for rule in ("one", *COMPLETE_RULES, "baseline", "fixed", "full", "lidar"):
        metrics = {k: daily[k].mean() for k in daily if k.startswith(rule + "_")}
        if rule + "_mse" in metrics:
            metrics[rule + "_rmse"] = np.sqrt(metrics.pop(rule + "_mse"))
        table.append(
            dict(
                rule=rule, **{k.removeprefix(rule + "_"): v for k, v in metrics.items()}
            )
        )
    pd.DataFrame(table).to_csv(OUT / "falkenberg_summary.csv", index=False)
    print(report)
    print(pd.DataFrame(table).to_string(index=False))


def test():
    lock = json.loads(PILOT_LOCK.read_text())
    if lock["fit_sha"] != fingerprint(FIT.read_bytes()) or lock[
        "archive_sha"
    ] != fingerprint(ARCHIVE.read_bytes()):
        raise ValueError("Pilot lock does not match current inputs")
    series, coverage = lookup(TEST)
    passed, coverage = paired(series, coverage, forecast())
    rows = scalar_forecasts(
        passed, np.asarray(lock["center"]), np.asarray(lock["covariance"])
    )
    daily = days(rows)
    if len(daily) < 2:
        raise ValueError(f"Fewer than two evaluable test days: {len(daily)}")
    save_coverage("test", coverage)
    rows.to_csv(OUT / "falkenberg_test_windows.csv", index=False)
    daily.to_csv(OUT / "falkenberg_test_days.csv", index=False)
    stats()


if __name__ == "__main__":
    stages = {"fetch": fetch, "fit": fit, "pilot": pilot, "test": test, "stats": stats}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=stages)
    stages[parser.parse_args().stage]()
