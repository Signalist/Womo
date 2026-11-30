"""Post-hoc familywise sensitivity analysis of the four confirmatory control cohorts.

Run from the repository root. Each draw resamples entire episodes and keeps all
schedules and revision intervals paired. Interval columns correspond to the
relative cost changes at K=1 and K=16, then the interaction in raw cost units.
"""
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path("results/extension")
DRAWS = 100_000
FAMILY_SIZE = 12  # three endpoints in each of the four system/split combinations


def family_intervals(frame, rng):
    costs = frame.pivot(index="id", columns=["layout", "interval"], values="J")
    locked = costs["locked"][[1, 16]].to_numpy()
    diff = costs["crossed"][[1, 16]].to_numpy() - locked
    if len(locked) != 768 or not (np.isfinite(locked).all() and np.isfinite(diff).all()):
        raise ValueError("Incomplete confirmatory cohort")

    def effects(delta, reference):
        return np.column_stack((100 * delta / reference, delta[:, 1] - delta[:, 0]))

    samples = []
    for start in range(0, DRAWS, 400):
        size = min(400, DRAWS - start)
        ids = rng.integers(len(diff), size=(size, len(diff)))
        samples.append(effects(diff[ids].mean(axis=1), locked[ids].mean(axis=1)))
    tail = 0.05 / (2 * FAMILY_SIZE)
    lo, hi = np.quantile(np.concatenate(samples), [tail, 1 - tail], axis=0)
    point = effects(diff.mean(axis=0, keepdims=True), locked.mean(axis=0, keepdims=True))[0]
    return zip(("K1_pct", "K16_pct", "interaction_cost"), point, lo, hi)


if __name__ == "__main__":
    rng = np.random.default_rng(20261130)
    rows = []
    for split in ("test", "confirm"):
        frame = pd.read_csv(RESULTS / f"feedback_{split}.csv")
        for system, cohort in frame.groupby("system", sort=True):
            for endpoint, point, lo, hi in family_intervals(cohort, rng):
                rows.append((split, system, endpoint, point, lo, hi))
    print(pd.DataFrame(rows, columns=["split", "system", "endpoint", "estimate", "lo", "hi"]).to_string(index=False))
