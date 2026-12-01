"""Reconstruct the full-panel decision from archived per-window score lotteries."""

import json

import numpy as np
import pandas as pd

from wake_stats import OUT


def replay():
    windows = pd.read_csv(OUT / "panel_windows.csv.gz")
    decisions = pd.read_csv(OUT / "panel_decisions.csv.gz").query("scale == 'full'")
    pilot = json.loads((OUT / "panel_pilot.json").read_text())["activities"]
    primary = json.loads((OUT / "panel_primary.json").read_text())
    samples = 65536
    rng = np.random.default_rng(70031)
    rows = []
    for row in decisions.itertuples():
        group = windows[
            (windows.subject == row.subject) & (windows.activity == row.activity)
        ]
        n = len(group) - len(group) % 3
        group = group.iloc[:n]
        truth = group.gap.mean()
        assert n == row.n and np.isclose(truth, row.gap)
        cal = pilot[str(row.activity)]["rules"]
        rule = min(cal, key=lambda k: (cal[k][0] + (n - 1) * cal[k][1]) / n)
        assert rule == row.pilot
        lead = group.leading.mean()
        lead_wrong = (lead > 0) != (truth > 0)
        np.testing.assert_allclose((lead - truth) ** 2, row.leading_mse, atol=1e-14)
        if rule == "leading":
            error_rate = float(lead_wrong)
            mse = (lead - truth) ** 2
        else:
            assert rule in ("biased", "unbiased")
            prob = group[rule + "_p"].to_numpy()
            values = group[[rule + "_" + key for key in "abc"]].to_numpy()
            weights = np.column_stack([prob, (1 - prob) / 2, (1 - prob) / 2])
            means = (weights * values).sum(axis=1)
            mse = (means.mean() - truth) ** 2 + (
                weights * (values - means[:, None]) ** 2
            ).sum() / n**2
            # Sample the axis mass and the oblique sign with separate random draws.
            wrong = 0
            for _ in range(samples // 1024):
                first = rng.random((1024, n)) < prob
                sign = rng.integers(1, 3, size=(1024, n))
                estimated = values[np.arange(n), np.where(first, 0, sign)].mean(axis=1)
                wrong += np.count_nonzero((estimated > 0) != (truth > 0))
            error_rate = wrong / samples
        np.testing.assert_allclose(mse, row.pilot_mse, rtol=3e-12, atol=1e-15)
        rows.append(
            (
                row.subject,
                abs(truth) * (error_rate - lead_wrong),
                truth**2 * error_rate * (1 - error_rate) / samples,
                lead_wrong,
            )
        )
    frame = pd.DataFrame(rows, columns=["subject", "regret", "mc_var", "lead_wrong"])
    groups = frame.groupby("subject")
    delta = groups.regret.mean().mean()
    se = np.sqrt((groups.mc_var.sum() / groups.size() ** 2).sum()) / len(groups)
    z = abs(delta - primary["paired_regret_difference"]) / np.hypot(
        se, primary["paired_monte_carlo_se"]
    )
    assert z < 5
    out = dict(
        full_panels=len(frame),
        leading_errors=int(frame.lead_wrong.sum()),
        second_draws=samples,
        regret_difference=delta,
        monte_carlo_se=se,
        discrepancy_in_combined_mc_se=z,
        subjects_with_positive_replayed_difference=int(
            (groups.regret.mean() > 0).sum()
        ),
    )
    (OUT / "panel_replay.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    replay()
