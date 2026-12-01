"""Retrospective hard-budget subset allocation on the existing lidar replay."""

from itertools import combinations, product
import json

import numpy as np
import pandas as pd

from falkenberg_audit import OUT, PILOT_LOCK, forecast
from falkenberg_data import TEST, lookup, paired


def allocate(values):
    """Maximize precomputed utility with an exact direction-window budget."""
    n, levels = values.shape
    states = np.full((n + 1, n + 1), -np.inf)
    previous = np.full_like(states, -1, dtype=int)
    states[0, 0] = 0.0
    for i, utility in enumerate(values):
        for spent in range(n + 1):
            supported = np.arange(min(levels, spent + 1))
            choices = states[i, spent - supported] + utility[supported]
            pick = int(np.argmax(choices))
            states[i + 1, spent] = choices[pick]
            previous[i + 1, spent] = supported[pick]
    selection = []
    spent = n
    for i in range(n, 0, -1):
        pick = previous[i, spent]
        selection.append(pick)
        spent -= pick
    return np.asarray(selection[::-1]), states[n, n]


def subset_menu(records, lock):
    contrast = np.stack([x["contrast"] for x in records])
    center = np.asarray(lock["center"])
    covariance = np.asarray(lock["covariance"])
    available = np.stack([x["radial"] for x in records]) - center[6:]
    baseline = contrast @ center[:6]
    gain = [np.zeros(len(records))]
    scores = [baseline]
    for cost in (1, 2, 3):
        values, estimates = [], []
        for beams in combinations(range(3), cost):
            indices = np.array([*beams, *(j + 3 for j in beams)])
            matrix = covariance[np.ix_(indices + 6, indices + 6)]
            cross = covariance[indices + 6, :6]
            penalty = max(1e-12, 0.001 * np.diag(matrix).mean())
            coefs = (
                contrast
                @ np.linalg.solve(matrix + penalty * np.eye(len(indices)), cross).T
            )
            values.append(np.einsum("ij,jk,ik->i", coefs, matrix, coefs))
            estimates.append(baseline + (coefs * available[:, indices]).sum(axis=1))
        chosen = np.argmax(values, axis=0)
        axis = np.arange(len(records))
        gain.append(np.array(values)[chosen, axis])
        scores.append(np.array(estimates)[chosen, axis])
    return np.column_stack(gain), np.column_stack(scores)


def audit():
    lock = json.loads(PILOT_LOCK.read_text())
    fitted_days = pd.read_csv(OUT / "falkenberg_test_days.csv").set_index("day")
    series, coverage = lookup(TEST)
    rows, _ = paired(series, coverage, forecast())
    results = []
    spectral_ratios = []
    for day, actual in fitted_days.iterrows():
        n = int(actual.n)
        panel = [x for x in rows if x["day"] == day][:n]
        gains, scores = subset_menu(panel, lock)
        spectra = np.linalg.svd(
            np.stack([row["contrast"].reshape(2, 3) for row in panel]), compute_uv=False
        )
        spectral_ratios.extend(
            (spectra[:, 0] / np.maximum(spectra[:, 1], 1e-15)).tolist()
        )
        true = float(actual.dense)
        np.testing.assert_allclose(
            scores[:, 0].mean() - true, actual.baseline_bias, atol=2e-14
        )
        np.testing.assert_allclose(
            scores[:, 1].mean() - true, actual.one_bias, atol=2e-14
        )
        np.testing.assert_allclose(
            scores[:, 3].mean() - true, actual.full_bias, atol=2e-14
        )
        counts, score = allocate(gains)
        assert counts.sum() == n
        # The short, original held-out day panels allow complete independent checks.
        indices = np.arange(n)
        exhaustive = max(
            gains[indices, trial].sum()
            for trial in product(range(4), repeat=n)
            if sum(trial) == n
        )
        np.testing.assert_allclose(score, exhaustive, atol=1e-14)
        estimate = scores[indices, counts].mean()
        results.append(
            dict(
                day=day,
                windows=n,
                zero=int((counts == 0).sum()),
                one=int((counts == 1).sum()),
                two=int((counts == 2).sum()),
                three=int((counts == 3).sum()),
                predicted_gain=float(score),
                fixed_gain=float(gains[:, 1].sum()),
                score_gap=estimate,
                truth=true,
                regret=abs(true) * float((estimate > 0) != (true > 0)),
                one_beam_regret=float(actual.one_regret),
                complete_regret=float(actual[lock["best_complete"] + "_regret"]),
            )
        )
    frame = pd.DataFrame(results).set_index("day")
    frame.to_csv(OUT / "falkenberg_allocation.csv")
    paired_difference = (frame.regret - frame.one_beam_regret).to_numpy()
    bootstrap_indices = np.random.default_rng(48821).integers(
        len(frame), size=(20000, len(frame))
    )
    resampled = paired_difference[bootstrap_indices].mean(axis=1)
    report = dict(
        days=len(frame),
        windows=int(frame.windows.sum()),
        by_cost=[int(frame[k].sum()) for k in ("zero", "one", "two", "three")],
        median_contrast_singular_ratio=float(np.median(spectral_ratios)),
        changed_days=int((frame.one != frame.windows).sum()),
        variance_utility_ratio=float(
            frame.predicted_gain.sum() / frame.fixed_gain.sum()
        ),
        interval_vs_fixed_one=np.quantile(resampled, [0.025, 0.975]).tolist(),
        winner_regret=float(frame.regret.mean()),
        fixed_one_regret=float(frame.one_beam_regret.mean()),
        calibrated_complete_regret=float(frame.complete_regret.mean()),
        rmse=float(np.sqrt(np.mean((frame.score_gap - frame.truth) ** 2))),
    )
    (OUT / "falkenberg_allocation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    audit()
