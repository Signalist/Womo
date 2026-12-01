"""Held-out paired forecast ranking from synchronized physical power recordings."""

import argparse
from itertools import combinations, product
import json

import h5py
import numpy as np
import pandas as pd

from acoustic_audit import seal
from falkenberg_allocation import allocate
from falkenberg_data import fingerprint
from turbine_source import APC, DATA, MANIFEST, STAGES, check
from wake_stats import OUT

FIT = OUT / "turbine_fit.json"
PILOT = OUT / "turbine_pilot.json"
GENERATOR = [f"WTsData/WT{i}/Power/Meas" for i in (1, 2, 3)]
INPUTS = ["WindTunnelData/PitotVelocity", "WindTunnelData/TurntableAngle"]
CONTROLS = ("one", "top", "triplets")
RULES = ("variable", *CONTROLS, "prior")
WINDOWS = 12


def arrays(run):
    name = f"DATA_test_{run}.nc"
    spec = next(s for s in json.loads(MANIFEST.read_text()) if s["name"] == name)
    path = DATA / name
    sha = check(path, spec)
    if not sha:
        raise ValueError(f"Missing or corrupted publisher member {name}")
    with h5py.File(path, "r") as f:
        high = np.ravel(f["Time"][:]).astype(float)
        raw = [np.ravel(f[field][:]).astype(float) for field in GENERATOR + INPUTS]
    time_step = np.median(np.diff(high))
    if not np.all(np.isfinite(high)) or not np.all(np.diff(high) > 0):
        raise ValueError(f"Unexpected high-rate times in {name}")
    if not 0.00035 <= time_step <= 0.00045:
        raise ValueError(f"Expected 2.5 kHz master time in {name}: {time_step}")
    if any(val.shape != high[::10].shape for val in raw):
        raise ValueError(f"Expected equal 250 Hz signal lengths in {name}")
    sample_time = high[::10] - high[0]
    half_bin = np.floor(2 * sample_time + 1e-7).astype(int)
    bins = np.bincount(half_bin)
    complete = bins == 125
    values = np.column_stack(
        [np.bincount(half_bin, weights=signal) / np.maximum(bins, 1) for signal in raw]
    )
    values[~complete] = np.nan
    blocks = values[: len(values) // 8 * 8].reshape(-1, 8, 5)
    index = np.flatnonzero(np.isfinite(blocks).all(axis=(1, 2)))
    blocks = blocks[index]
    return (
        blocks,
        index,
        dict(
            run=run,
            publisher_sha256=sha,
            source_step=time_step,
            input_samples=len(sample_time),
            time_bins=len(values),
            valid_windows=len(index),
            invalid_windows=len(values) // 8 - len(index),
        ),
    )


def run_vectors(ids):
    daily, raw = [], {}
    for run in ids:
        blocks, starts, row = arrays(run)
        if not len(blocks):
            raise ValueError(f"No complete windows for run {run}")
        raw[run] = (blocks[:, :6, :].reshape(-1, 30), blocks[:, 6:, :3], starts)
        daily.append(row)
    return raw, daily


def fit():
    data, cover = run_vectors(STAGES["fit"])
    x = np.concatenate([a[0] for a in data.values()])
    y = np.concatenate([a[1] for a in data.values()])
    baseline = x[:, -5:-2]
    delta = (y - baseline[:, None, :]).reshape(-1, 6)
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1e-10)
    standardized = (x - center) / scale
    normal = standardized.T @ standardized / len(x) + 0.01 * np.eye(x.shape[1])
    coefficients = np.linalg.solve(normal, standardized.T @ delta / len(x))
    seal(
        FIT,
        dict(
            center=center.tolist(),
            scale=scale.tolist(),
            offset=delta.mean(0).tolist(),
            coefficients=coefficients.tolist(),
            fit_coverage=cover,
        ),
    )
    print("Fit samples:", len(x), flush=True)


def rows(ids):
    vectors, coverage = run_vectors(ids)
    model = json.loads(FIT.read_text())
    evaluated = {}
    for run, (x, y, start) in vectors.items():
        baseline = x[:, -5:-2][:, None, :]
        correction = (
            (x - np.asarray(model["center"]))
            / np.asarray(model["scale"])
            @ np.asarray(model["coefficients"])
            + np.asarray(model["offset"])
        ).reshape(-1, 2, 3)
        gap = ((y - baseline) ** 2 - (y - baseline - correction) ** 2).mean((1, 2))
        residual = y - baseline - correction / 2
        d = correction.reshape(-1, 6) / 3
        truth = np.einsum("ij,ij->i", d, residual.reshape(-1, 6))
        np.testing.assert_allclose(gap, truth, rtol=1e-11, atol=5e-12)
        evaluated[run] = (d, residual.reshape(-1, 6), truth, start)
    return evaluated, coverage


def menu(d, res, pilot_mean, covariance):
    n = len(d)
    center = d @ pilot_mean
    observed = res - pilot_mean
    estimate = np.broadcast_to(center[:, None], (n, 4)).copy()
    value = np.zeros((n, 4))
    subset_choice = np.zeros((n, 4), dtype=int)
    for count in (1, 2, 3):
        best_gain = np.full(n, -np.inf)
        for chosen in combinations(range(3), count):
            idx = np.array([*chosen, *(j + 3 for j in chosen)])
            unseen = np.setdiff1d(np.arange(6), idx)
            cov_obs = covariance[np.ix_(idx, idx)]
            cov_hidden = covariance[np.ix_(idx, unseen)]
            ridge = max(1e-12, 0.001 * np.diag(cov_obs).mean())
            decoder = np.linalg.solve(cov_obs + ridge * np.eye(len(idx)), cov_hidden)
            coef = d[:, idx] + d[:, unseen] @ decoder.T
            pred = center + np.einsum("ij,ij->i", coef, observed[:, idx])
            cov_with_score = ((d @ covariance[:, idx]) * coef).sum(1)
            var = np.einsum("ij,jk,ik->i", coef, cov_obs, coef)
            gain = 2 * cov_with_score - var

            # Check the score directly after filling only the unobserved slots.
            direct = np.broadcast_to(pilot_mean, res.shape).copy()
            direct[:, idx] = res[:, idx]
            direct[:, unseen] += observed[:, idx] @ decoder
            np.testing.assert_allclose(
                pred, (d * direct).sum(1), rtol=5e-12, atol=5e-12
            )

            improves = gain > best_gain
            estimate[improves, count] = pred[improves]
            best_gain[improves] = gain[improves]
            subset_choice[improves, count] = sum(1 << j for j in chosen)
        value[:, count] = best_gain
    return estimate, value, subset_choice


def check_search(gain, expected):
    best = []
    split = len(gain) // 2
    for start, stop in [(0, split), (split, len(gain))]:
        combinations_array = np.array(
            list(product(range(4), repeat=stop - start)), dtype=int
        )
        candidates = gain[np.arange(start, stop), combinations_array].sum(1)
        ranks = combinations_array.sum(axis=1)
        table = np.full(3 * (stop - start) + 1, -np.inf)
        np.maximum.at(table, ranks, candidates)
        best.append(table)
    valid = np.arange(len(best[0]))
    valid = valid[(0 <= WINDOWS - valid) & (WINDOWS - valid < len(best[1]))]
    np.testing.assert_allclose(
        np.max(best[0][valid] + best[1][WINDOWS - valid]),
        expected,
        rtol=5e-12,
        atol=5e-12,
    )


def score_panel(estimate, value, truth, check_exhaustive=False):
    assert len(truth) == WINDOWS
    count, target = allocate(value)
    assert count.sum() == WINDOWS
    if check_exhaustive:
        check_search(value, target)
    windows = np.arange(WINDOWS)
    chosen = estimate[windows, count]
    top = np.argsort(-value[:, 3], kind="stable")[: WINDOWS // 3]
    top_score = estimate[:, 0].copy()
    top_score[top] = estimate[top, 3]
    gap = truth.mean()
    np.testing.assert_allclose(estimate[:, 3], truth, rtol=1e-11, atol=5e-12)
    correction = (estimate[:, 3] - estimate[:, 0]).reshape(-1, 3)
    sampled = np.asarray(list(product(range(3), repeat=WINDOWS // 3)), dtype=int)
    triplets = estimate[:, 0].mean() + correction[
        np.arange(WINDOWS // 3), sampled
    ].mean(1)
    options = dict(
        variable=chosen.mean(),
        one=estimate[:, 1].mean(),
        top=top_score.mean(),
        triplets=triplets,
        prior=estimate[:, 0].mean(),
    )
    metrics = dict(
        dense_gap=gap, objective=target, one_objective=float(value[:, 1].sum())
    )
    for j in range(4):
        metrics[f"n{j}"] = int((count == j).sum())
    for k, estimator in options.items():
        vote = np.mean(estimator > 0)
        metrics[f"{k}_vote"] = vote
        metrics[f"{k}_regret"] = abs(gap) * ((1 - vote) if gap > 0 else vote)
        metrics[f"{k}_mse"] = np.mean((estimator - gap) ** 2)
    return metrics


def panel_scores(data, lock):
    panels = []
    for run, (d, res, truth, starts) in data.items():
        e, g, _ = menu(
            d, res, np.array(lock["residual_mean"]), np.array(lock["residual_cov"])
        )
        for i in range(0, len(d) - WINDOWS + 1, WINDOWS):
            sl = slice(i, i + WINDOWS)
            summary = score_panel(e[sl], g[sl], truth[sl], check_exhaustive=i == 0)
            trace = "APC" if run in APC else ((run - 1) % 9) + 1
            panels.append(dict(run=run, trace=trace, start=starts[i], **summary))
    return pd.DataFrame(panels)


def aggregate(panels, metric):
    return panels.groupby(["trace", "run"])[metric].mean().groupby(level="trace").mean()


def pilot():
    data, coverage = rows(STAGES["pilot"])
    res = np.concatenate([v[1] for v in data.values()])
    lock = dict(
        fit_sha=fingerprint(FIT.read_bytes()),
        residual_mean=res.mean(0).tolist(),
        residual_cov=np.cov(res, rowvar=False, ddof=0).tolist(),
        pilot_coverage=coverage,
    )
    groups = panel_scores(data, lock)
    risk = {m: float(aggregate(groups, m + "_regret").mean()) for m in CONTROLS}
    lock.update(best=min(CONTROLS, key=risk.get), pilot_risk=risk)
    seal(PILOT, lock)
    groups.to_csv(OUT / "turbine_pilot_panels.csv", index=False)
    print("Pilot regret:", risk, "locked:", lock["best"], flush=True)


def next_regrets(panels):
    grouped = panels.assign(later=panels.groupby("run").dense_gap.shift(-1)).dropna(
        subset="later"
    )
    out = {}
    for rule in RULES:
        chosen = grouped[rule + "_vote"]
        wrong = np.where(grouped.later > 0, 1 - chosen, chosen)
        loss = grouped.assign(next_regret=grouped.later.abs() * wrong)
        out[rule] = float(aggregate(loss, "next_regret").mean())
    return out


def stats():
    by_panel = pd.read_csv(OUT / "turbine_test_panels.csv")
    frozen = json.loads(PILOT.read_text())
    chosen = frozen["best"]
    primary = aggregate(by_panel, "variable_regret") - aggregate(
        by_panel, chosen + "_regret"
    )
    rng = np.random.default_rng(53940)
    draws = rng.integers(len(primary), size=(20000, len(primary)))
    interval = np.quantile(primary.to_numpy()[draws].mean(1), [0.025, 0.975])
    sign = np.asarray(list(product([-1, 1], repeat=len(primary))))
    sign_p = np.mean(np.abs(sign @ primary.to_numpy()) >= abs(primary.sum()) - 1e-12)
    later = next_regrets(by_panel)
    outcomes = {
        name: dict(
            rmse=float(np.sqrt(aggregate(by_panel, name + "_mse").mean())),
            regret=float(aggregate(by_panel, name + "_regret").mean()),
            later_regret=later[name],
        )
        for name in RULES
    }
    variable_mse = aggregate(by_panel, "variable_mse")
    baseline_mse = aggregate(by_panel, chosen + "_mse")
    rmse_ratio = np.sqrt(
        variable_mse.to_numpy()[draws].mean(1) / baseline_mse.to_numpy()[draws].mean(1)
    )
    pilot = pd.read_csv(OUT / "turbine_pilot_panels.csv")
    fixed_ridge = bool(aggregate(pilot, "dense_gap").mean() > 0)
    by_panel["fixed_pilot_regret"] = by_panel.dense_gap.abs() * (
        (by_panel.dense_gap > 0) != fixed_ridge
    )
    out = dict(
        panels=len(by_panel),
        runs=int(by_panel.run.nunique()),
        traces=len(primary),
        scored_windows=len(by_panel) * WINDOWS,
        counts=[int(by_panel[f"n{k}"].sum()) for k in range(4)],
        ridge_winner_panels=int((by_panel.dense_gap > 0).sum()),
        best_budgeted_control=chosen,
        regret_difference=float(primary.mean()),
        by_trace={str(i): v for i, v in primary.items()},
        bootstrap_interval=interval.tolist(),
        paired_sign_reference=float(sign_p),
        outcomes=outcomes,
        secondary_rmse_by_trace={
            str(k): [float(np.sqrt(v)), float(np.sqrt(baseline_mse[k]))]
            for k, v in variable_mse.items()
        },
        secondary_rmse_ratio_interval=np.quantile(rmse_ratio, [0.025, 0.975]).tolist(),
        secondary_fixed_pilot_forecast="ridge" if fixed_ridge else "persistence",
        secondary_fixed_pilot_regret=float(
            aggregate(by_panel, "fixed_pilot_regret").mean()
        ),
    )
    (OUT / "turbine_primary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


def test():
    lock = json.loads(PILOT.read_text())
    if lock["fit_sha"] != fingerprint(FIT.read_bytes()):
        raise ValueError("Pilot is locked to a different forecast")
    data, cover = rows(STAGES["test"])
    correct_groups = set(range(5, 10))
    table = panel_scores(data, lock)
    if set(table.trace) != correct_groups:
        raise ValueError("Held-out trace coverage disagrees with preregistration")
    table.to_csv(OUT / "turbine_test_panels.csv", index=False)
    pd.DataFrame(cover).to_csv(OUT / "turbine_test_sources.csv", index=False)
    stats()


def transfer():
    lock = json.loads(PILOT.read_text())
    if lock["fit_sha"] != fingerprint(FIT.read_bytes()):
        raise ValueError("Pilot is locked to a different forecast")
    data, source = rows(APC)
    panels = panel_scores(data, lock)
    panels["control"] = np.where(
        panels.run <= 243, "curtailment", "yaw_and_curtailment"
    )
    panels.to_csv(OUT / "turbine_apc_panels.csv", index=False)
    pd.DataFrame(source).to_csv(OUT / "turbine_apc_sources.csv", index=False)
    result = {}
    for name, group in [
        (label, group) for label, group in panels.groupby("control")
    ] + [("overall", panels)]:
        later = next_regrets(group)
        result[name] = dict(
            runs=int(group.run.nunique()),
            panels=len(group),
            ridge_winner_panels=int((group.dense_gap > 0).sum()),
            readout_counts=[int(group[f"n{k}"].sum()) for k in range(4)],
            outcomes={
                rule: dict(
                    rmse=float(np.sqrt(aggregate(group, rule + "_mse").mean())),
                    regret=float(aggregate(group, rule + "_regret").mean()),
                    later_regret=later[rule],
                )
                for rule in RULES
            },
        )
    (OUT / "turbine_apc.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    actions = dict(fit=fit, pilot=pilot, test=test, stats=stats, transfer=transfer)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=actions)
    actions[parser.parse_args().stage]()
