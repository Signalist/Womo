"""Exploratory paired contrast between estimators on identical physical episodes."""
import numpy as np
import pandas as pd
from matched_control import OUT, SPLITS
from matched_stats import DRAWS


def interaction(raw):
    table = raw.pivot(index=["seed", "id"], columns=["layout", "policy"], values="J")
    delta = (table["locked", "blind"] - table["locked", "observed"]
             - table["crossed", "blind"] + table["crossed", "observed"])
    return delta.unstack("id").sort_index(axis=1)


def main():
    rows = []
    rng = np.random.default_rng(31117)
    for split in ("fd", "spectral"):
        neural = pd.read_csv(OUT / f"neural_{split}.csv.gz")
        physical = pd.read_csv(OUT / f"matched_{split}.csv.gz").assign(seed=0)
        physical = physical[physical.id < SPLITS[split][0] + 128]
        for system in ("burgers", "reaction"):
            a = interaction(physical[physical.system == system])
            b = interaction(neural[neural.system == system])
            assert a.columns.equals(b.columns)
            differences = a.to_numpy() - b.to_numpy()
            seeds, episodes = differences.shape
            batches = []
            for start in range(0, DRAWS, 250):
                n = min(250, DRAWS-start)
                s = rng.integers(seeds, size=(n, seeds, 1))
                e = rng.integers(episodes, size=(n, 1, episodes))
                batches.append(differences[s, e].mean(axis=(1, 2)))
            lo, hi = np.quantile(np.concatenate(batches), [.05/8, 1-.05/8])
            rows.append(dict(split=split,system=system,episodes=episodes,seeds=seeds,
                             physics=a.to_numpy().mean(),neural=b.to_numpy().mean(),
                             difference=differences.mean(),lo_family=lo,hi_family=hi))
    pd.DataFrame(rows).to_csv(OUT / "estimator_interaction.csv", index=False)


if __name__ == "__main__":
    main()
