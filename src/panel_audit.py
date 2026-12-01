"""Exact conditional risk and simulated winner decisions for sealed audit panels."""

import argparse
import json

import numpy as np
import pandas as pd

from panel_data import LOCK, RULES, moments
from wake_stats import OUT

REPS = 8192
SIZES = ("one", "three", "twelve", "forty_eight", "full")
COUNTS = (1, 3, 12, 48, None)


def choose(cal, n):
    names = RULES if n % 3 == 0 else RULES[:-1]

    def predicted(name):
        a, b = cal["rules"][name]
        return (a - b) / n + b

    return min(names, key=predicted)


def prepare(g):
    result = {"gap": g.gap.to_numpy(), "leading": g.leading.to_numpy()}
    for r in ("biased", "unbiased"):
        result[r] = g[[r + c for c in ("_p", "_a", "_b", "_c")]].to_numpy()
    for r in RULES[:-1]:
        result[r + "_bias"], result[r + "_var"] = moments(g, r)
    return result


def panel(raw, start, n, label, subject, activity, cal):
    gap = raw["gap"][start : start + n]
    truth = gap.mean()
    take = slice(start, start + n)
    pilot = choose(cal, n)
    small = choose(cal, 1)
    rng = np.random.default_rng([81362, subject, activity, n, start])
    row = dict(
        subject=subject,
        activity=activity,
        scale=label,
        start=start,
        n=n,
        gap=truth,
        pilot=pilot,
        one_rule=small,
    )
    wins = {}
    # One random number per window makes the comparisons paired, while keeping
    # measurement choices independent across the windows of each design.
    uniform = rng.random((n, REPS))
    for r in RULES:
        if r == "stratified":
            if n % 3:
                continue
            trip = gap.reshape(-1, 3)
            ix = (uniform[::3] * 3).astype(int)
            est = trip[np.arange(len(trip))[:, None], ix].mean(0)
            bias = 0.0
            var = trip.var(1).sum() / len(trip) ** 2
        else:
            bias = raw[r + "_bias"][take].mean()
            var = raw[r + "_var"][take].sum() / n**2
            if r == "leading":
                est = np.broadcast_to(raw[r][take].mean(), REPS)
            else:
                p, a, b, c = raw[r][take].T[:, :, None]
                est = np.where(
                    uniform < p, a, np.where(uniform < (1 + p) / 2, b, c)
                ).mean(0)
        wrong = (est > 0) != (truth > 0)
        wins[r] = wrong
        row.update(
            {
                r + "_mse": var + bias * bias,
                r + "_bias": bias,
                r + "_wrong": wrong.mean(),
                r + "_regret": abs(truth) * wrong.mean(),
            }
        )
    for alias, r in [("pilot", pilot), ("one_rule", small)]:
        for metric in ("mse", "bias", "wrong", "regret"):
            row[alias + "_" + metric] = row[r + "_" + metric]
    diff = abs(truth) * (wins[pilot].astype(float) - wins[small])
    row["paired_mc_variance"] = diff.var(ddof=1) / REPS
    row["fixed_wrong"] = float((truth > 0) != cal["fixed_ridge"])
    row["fixed_regret"] = row["fixed_wrong"] * abs(truth)
    return row


def panels():
    df = pd.read_csv(OUT / "panel_windows.csv.gz")
    cal = json.loads(LOCK.read_text())["activities"]
    rows = []
    for (subject, activity), g in df.groupby(["subject", "activity"]):
        raw = prepare(g)
        gcal = cal[str(activity)]
        for label, count in zip(SIZES, COUNTS):
            n = count or (len(g) // 3 * 3)
            if n == 0:
                continue
            for start in range(0, len(g) - n + 1, n):
                rows.append(
                    panel(raw, start, n, label, int(subject), int(activity), gcal)
                )
    pd.DataFrame(rows).to_csv(
        OUT / "panel_decisions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


def stats():
    df = pd.read_csv(OUT / "panel_decisions.csv.gz")
    summary = []
    choices = []
    for label in SIZES:
        d = df[df.scale == label]
        for name in (*RULES, "pilot", "one_rule", "fixed"):
            v = d.groupby("subject").mean(numeric_only=True)
            metrics = {
                key: (
                    float(v[name + "_" + key].mean())
                    if name + "_" + key in v
                    else np.nan
                )
                for key in ("mse", "bias", "wrong", "regret")
            }
            summary.append(
                dict(
                    scale=label,
                    rule=name,
                    panels=len(d),
                    subjects=len(v),
                    rmse=np.sqrt(metrics.pop("mse")),
                    **metrics
                )
            )
        for (small, pilot), g in d.groupby(["one_rule", "pilot"]):
            choices.append(
                dict(
                    scale=label,
                    small=small,
                    panel=pilot,
                    count=len(g),
                    improved_mse=int((g.pilot_mse < g.one_rule_mse).sum()),
                )
            )
    result = pd.DataFrame(summary)
    result.to_csv(OUT / "panel_summary.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "panel_choices.csv", index=False)
    full = df[df.scale == "full"].copy()
    full["difference"] = full.pilot_regret - full.one_rule_regret
    sub = full.groupby("subject").difference.mean()
    idx = np.random.default_rng(81363).integers(len(sub), size=(20000, len(sub)))
    interval = np.quantile(sub.to_numpy()[idx].mean(1), [0.025, 0.975])
    sizes = full.groupby("subject").size()
    mc_se = np.sqrt(
        (full.groupby("subject").paired_mc_variance.sum() / sizes**2).sum()
    ) / len(sub)
    switched = full.pilot != full.one_rule
    report = dict(
        subjects=len(sub),
        panels=len(full),
        switched=int(switched.sum()),
        improved_mse_when_switched=int(
            (switched & (full.pilot_mse < full.one_rule_mse)).sum()
        ),
        paired_regret_difference=float(sub.mean()),
        lower=float(interval[0]),
        upper=float(interval[1]),
        paired_monte_carlo_se=float(mc_se),
        reps=REPS,
        min_n=int(full.n.min()),
        max_n=int(full.n.max()),
    )
    (OUT / "panel_primary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    print(result[result.scale == "full"].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("panels", "stats"))
    {"panels": panels, "stats": stats}[p.parse_args().stage]()
