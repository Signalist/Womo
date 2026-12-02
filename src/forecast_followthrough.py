"""Replay budgeted forecast choices before scoring a later hidden field."""
import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from evaluate import Neural
from observer import Filter, Physics
from sparse_purchase import audit_ranking
from world import N, REGIMES, SYSTEMS, generate

CONFIG = Path("configs/icml")
RESULTS = Path("results/icml")
CANDIDATES = ("frozen", "joint", "hip")
SEEDS = (11, 17, 23, 37, 41)
ORIGIN, CHOICE, FUTURE = 19, 23, 27


def cohort(system, first, count):
    ids = np.arange(first, first + count)
    standard = generate(system, ids[:count//2])
    omitted = generate(system, ids[count//2:], extra=True)
    return {key: np.concatenate((standard[key], omitted[key])) for key in standard}


def issue(system, config, observations, masks, commands):
    physics = Physics(system)
    methods = [Filter(physics, len(commands), method, **config[method])
               for method in CANDIDATES[:2]]
    methods.extend(Neural(system, "hip", seed) for seed in SEEDS)
    issued = {}
    for t in range(CHOICE + 1):
        seen = masks[:, t]
        values = observations[:, t]
        prev = commands[:, t-1] if t else None
        for method in methods:
            method.update(values, seen, prev)
        if t in (ORIGIN, CHOICE):
            plan = commands[:, t:t+4]
            components = [model.forecast(plan)[3] for model in methods]
            issued[t] = np.stack(components[:2] + [np.mean(components[2:], axis=0)], axis=1)
    return issued[ORIGIN], issued[CHOICE]


def margins(loss):
    winner = loss.mean(axis=2).argmin(axis=1)
    ids = np.arange(len(winner))
    gaps = loss - loss[ids, winner][:, None, :]
    standardized = gaps.mean(2) / (gaps.std(2, ddof=1)/2+1e-12)
    standardized[ids, winner] = np.inf
    return winner, standardized.min(axis=1)


def prepare(system, config, first, count, panel_seed):
    data = cohort(system, first, count)
    masks = data["mask"][:, 1]
    unseen = ~masks.any(axis=1)
    rng = np.random.default_rng(panel_seed)
    extra = np.stack([rng.choice(np.flatnonzero(row), 4, replace=False) for row in unseen])
    latent = unseen.copy()
    np.put_along_axis(latent, extra, False, axis=1)
    common = np.where(masks[:, :CHOICE+1], data["noisy"][:, :CHOICE+1], 0)
    initial, future = issue(system, config, common, masks[:, :CHOICE+1], data["a"][:, :FUTURE])
    common_idx = np.where(masks[:, CHOICE])[1].reshape(count, 4)
    visible = np.take_along_axis(common[:, CHOICE], common_idx, axis=1)
    predicted = np.take_along_axis(initial[:, :, 0], common_idx[:, None, :], axis=2)
    losses = (predicted - visible[:, None, :])**2
    winner, score = margins(losses)
    return data, extra, latent, initial, future, losses, winner, score


def later_losses(truth, hidden, forecasts):
    error = (forecasts.astype(float) - truth[:, None])**2
    u = (error[:, :, 0] * hidden[:, None]).sum(2) / hidden.sum(1)[:, None]
    if error.shape[2] == 2:
        return (u + error[:, :, 1].mean(2))/2
    return u


def replay(system, config, index):
    cal, _, cal_hidden, _, cal_future, *_ = prepare(system, config, 3305000, 256, 946311+index)
    cal_means = later_losses(cal["x"][:, FUTURE], cal_hidden, cal_future).mean(axis=0)
    best_fixed = cal_means.argmin()

    data, extra, hidden, initial, future, losses, winner, score = prepare(
        system, config, 3310000, 512, 946301+index
    )
    n = len(winner)
    budget = n//4
    rank = np.argsort(score, kind="stable")[:budget]
    verdicts = np.full(n, -1)
    ledger = []

    def completion(ids):
        positions = extra[ids]
        observed = np.take_along_axis(data["noisy"][ids, CHOICE], positions, axis=1)
        forecast = np.take_along_axis(initial[ids, :, 0], positions[:, None, :], axis=2)
        full = (losses[ids].sum(2) + ((forecast - observed[:, None, :])**2).sum(2))/8
        verdict = full.argmin(axis=1)
        differs = full[np.arange(len(ids)), winner[ids]] - full.min(axis=1)
        return verdict, differs > 1e-12

    def buy(ids):
        assert np.all(verdicts[ids] < 0)
        verdicts[ids], errors = completion(ids)
        ledger.extend(ids.tolist())
        return errors

    adaptive, certificate = audit_ranking(rank, n, buy, np.random.default_rng(635346+index),
                                          alpha=Fraction(1,40))
    assert adaptive.tolist() == ledger
    # All choices are committed before future truth is used. The census below
    # also supplies labels for each policy's counterfactual purchase ledger.
    complete, wrong = completion(np.arange(n))
    assert np.array_equal(complete[adaptive], verdicts[adaptive])
    uniform = np.random.default_rng(838225+index).choice(n, budget, replace=False)
    selections = {"adaptive": adaptive, "direct": rank, "uniform": uniform}
    choices = {"preview": winner, "fixed": np.full(n, best_fixed)}
    for name, paid in selections.items():
        selected = winner.copy()
        selected[paid] = complete[paid]
        choices[name] = selected

    future_losses = later_losses(data["x"][:, FUTURE], hidden, future)
    ids = np.arange(n)
    forecasts = {name: future_losses[ids, decision] for name, decision in choices.items()}
    gains = forecasts["preview"] - future_losses[ids, complete]
    positive = np.sort(gains[gains > 0])[::-1][:budget]
    oracle = min(budget, int(wrong.sum()))
    assert certificate["corrected"] == int(wrong[adaptive].sum())
    stats = dict(fixed_candidate=CANDIDATES[best_fixed],
                 calibration_mse=dict(zip(CANDIDATES, cal_means.tolist())),
                 oracle_current=oracle, audit=certificate,
                 actual_current_ratio=certificate["corrected"]/oracle if oracle else 1.,
                 current_coverage=certificate["denominator_upper"] >= oracle,
                 future_oracle_mse=float(forecasts["preview"].mean()-positive.sum()/n),
                 future_menu_oracle_mse=float(future_losses.min(axis=1).mean()),
                 positive_switches=int(np.sum(gains > 0)), negative_switches=int(np.sum(gains < 0)))
    policy = {}
    for name, loss in forecasts.items():
        switched = choices[name] != winner
        policy[name] = dict(mse=float(loss.mean()), changes=int(switched.sum()),
                            mean_gain_if_changed=float(np.mean((forecasts["preview"]-loss)[switched]))
                            if switched.any() else None)
    stats["policies"] = policy

    regime = data["ids"] % len(REGIMES)
    omitted = ids >= n//2
    rng = np.random.default_rng(545813+index)
    strata = [ids[(regime == r) & (omitted == shift)]
              for shift in (False, True) for r in range(len(REGIMES))]
    draws = [rng.choice(group, size=(20000, len(group)), replace=True) for group in strata]
    comparisons = {}
    for name in ("direct", "fixed", "preview", "uniform"):
        pair = np.column_stack((forecasts["adaptive"], forecasts[name]))
        avg = sum(pair[draw].sum(1) for draw in draws)/n
        effect = 1 - pair[:, 0].mean()/pair[:, 1].mean()
        limits = np.quantile(1 - avg[:, 0]/avg[:, 1], [.0125, .9875]).tolist()
        comparisons[name] = dict(relative_reduction=float(effect), interval=limits,
                                 passes=bool(effect >= .05 and limits[0] > 0))
    stats["comparisons"] = comparisons
    stats["passes"] = all(comparisons[k]["passes"] for k in ("direct", "fixed"))
    stats["strata"] = [dict(omitted=bool(omitted[g[0]]), regime=REGIMES[regime[g[0]]], count=len(g),
                           adaptive=float(forecasts["adaptive"][g].mean()),
                           direct=float(forecasts["direct"][g].mean()),
                           preview=float(forecasts["preview"][g].mean()),
                           fixed=float(forecasts["fixed"][g].mean()))
                       for g in strata]
    with (RESULTS / f"forecast_followthrough_{system}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        membership = {name: set(bought.tolist()) for name, bought in selections.items()}
        writer.writerow(["trajectory", "omitted_term", "regime", "margin", "current_error", "preview_model",
                         "completed_model", "future_completed_mse"] + list(forecasts) + [f"bought_{name}" for name in membership])
        for i in ids:
            writer.writerow([int(data["ids"][i]), int(omitted[i]), REGIMES[regime[i]], score[i],
                             int(wrong[i]), CANDIDATES[winner[i]], CANDIDATES[complete[i]],
                             future_losses[i, complete[i]]] +
                            [v[i] for v in forecasts.values()] + [int(i in m) for m in membership.values()])
    return stats


def main():
    assets = json.loads((CONFIG/"forecast_followthrough_assets.json").read_text())
    for path, digest in assets.items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected model asset {path}")
    controls = json.loads(Path("configs/selected.json").read_text())
    out = {system: replay(system, controls[system], i) for i, system in enumerate(SYSTEMS)}
    (RESULTS/"forecast_followthrough.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
