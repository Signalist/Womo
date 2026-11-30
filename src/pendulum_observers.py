"""Train and compare two budget-matched treatments of a zero innovation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from matched_control import OUT
from pendulum_control import batch
from pendulum_model import FIT, SEEDS, fit_directory, train
from pendulum_native_replay import replay
from revision_stats import crossed_bootstrap

FIRST, COUNT = 209000, 256
VARIANTS = ("ordinary", "centered")
LAYOUTS = ("locked", "crossed")
POLICIES = ("blind", "self", "observed")
RAW = OUT / "pendulum_observers.csv.gz"


def fit(job):
    variant, seed = job
    train(seed, variant)


def fit_all(workers):
    jobs = [(variant, seed) for seed in SEEDS for variant in VARIANTS]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(fit, jobs))


def execute(job):
    variant, seed, ids = job
    rows = batch((seed, ids), variant=variant, policies=POLICIES)
    for row in rows:
        row["observer"] = variant
    return rows


def evaluate(workers):
    chunks = np.array_split(np.arange(FIRST, FIRST + COUNT), 16)
    jobs = [(v, seed, ids) for ids in chunks for seed in SEEDS for v in VARIANTS]
    with ProcessPoolExecutor(workers) as pool:
        data = pd.DataFrame(row for result in pool.map(execute, jobs) for row in result)
    data.to_csv(RAW, index=False, compression={"method": "gzip", "mtime": 0})


def verify_design(raw):
    index = ["observer", "seed", "id", "layout", "policy"]
    expected = pd.MultiIndex.from_product([VARIANTS, SEEDS, range(FIRST, FIRST + COUNT),
                                           LAYOUTS, POLICIES], names=index)
    actual = raw.set_index(index).index
    assert actual.is_unique and actual.sort_values().equals(expected.sort_values())
    origin = raw.proposed.map(lambda v: tuple(json.loads(v)[0]))
    assert raw.assign(origin=origin).groupby(index[:-1]).origin.nunique().eq(1).all()
    blind = raw[(raw.policy == "blind") & (raw.timeouts == 0)]
    assert (blind.actions.map(json.loads) == blind.proposed.map(lambda v: json.loads(v)[0])).all()
    centered = raw[raw.observer == "centered"].set_index(["seed", "id", "layout", "policy"])
    blind, self_read = (centered.xs(p, level="policy") for p in ("blind", "self"))
    clean = (blind.timeouts == 0) & (self_read.timeouts == 0)
    for field in ("J", "actions", "proposed"):
        assert blind.loc[clean, field].equals(self_read.loc[clean, field]), field
    return int(clean.sum())


def statistics():
    raw = pd.read_csv(RAW)
    checked = verify_design(raw)
    wide = raw.pivot(index=["seed", "id"], columns=["observer", "layout", "policy"], values="J")
    wide = wide.sort_index(axis=1)
    differences = pd.DataFrame(index=wide.index)
    groups = []
    for layout in LAYOUTS:
        readings, measured = {}, {}
        for v in VARIANTS:
            costs = wide[v, layout].loc[:, list(POLICIES)]
            readings[v] = costs["self"] - costs["observed"]
            measured[v] = costs["observed"]
            groups.append(dict(observer=v, layout=layout, **costs.mean().to_dict(),
                               reading=readings[v].mean()))
        differences["reading_" + layout] = readings["centered"] - readings["ordinary"]
        differences["measured_" + layout] = measured["centered"] - measured["ordinary"]
    primary = pd.DataFrame({
        "reading": (differences.reading_locked + differences.reading_crossed) / 2,
        "measured_cost": (differences.measured_locked + differences.measured_crossed) / 2,
        "reading_layout_interaction": differences.reading_locked - differences.reading_crossed,
    })
    means, draws = crossed_bootstrap(primary, list(primary), np.random.default_rng(209191), lambda v: v)
    limits = np.quantile(draws, [.025 / 3, 1 - .025 / 3], axis=0)
    effects = pd.DataFrame(dict(contrast=primary.columns, estimate=means, lo=limits[0], hi=limits[1]))
    effects.to_csv(OUT / "pendulum_observer_effects.csv", index=False)
    pd.DataFrame(groups).to_csv(OUT / "pendulum_observer_costs.csv", index=False)
    by_seed = primary.groupby(level="seed").mean()
    for v in VARIANTS:
        path = fit_directory(v)
        by_seed["best_val_" + v] = [pd.read_csv(path / str(s) / "curve.csv").val.min() for s in by_seed.index]
    by_seed.to_csv(OUT / "pendulum_observer_seeds.csv")
    print(effects.to_string(index=False), flush=True)
    print(f"{checked} centered blind/self pairs identical; {raw.timeouts.sum()} timeouts", flush=True)


def audit():
    raw = pd.read_csv(RAW)
    pairs = verify_design(raw)
    max_error = replay(raw)
    # Validate that computing the unused alternative did not change the ordinary fit.
    for seed in SEEDS:
        a, b = (torch.load(root / str(seed) / "best.pt", weights_only=True, map_location="cpu")
                for root in (FIT, fit_directory("ordinary")))
        assert a.keys() == b.keys()
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    record = dict(executions=len(raw), native_replay_max_error=max_error,
                  timeouts=int(raw.timeouts.sum()), identical_centered_pairs=pairs,
                  ordinary_checkpoints_identical_to_previous=len(SEEDS))
    (OUT / "pendulum_observer_replay.json").write_text(json.dumps(record, indent=2) + "\n")


def compare(clean):
    columns = ["observer", "seed", "id", "layout", "policy"]
    def outcomes(path):
        frame = pd.read_csv(path).drop(columns=["boundary_ms", "peak_ms"])
        return frame.set_index(columns).sort_index()
    pd.testing.assert_frame_equal(outcomes(RAW), outcomes(clean / RAW), check_exact=True)
    for v in VARIANTS:
        for seed in SEEDS:
            for name in ("best.pt", "curve.csv"):
                path = fit_directory(v) / str(seed) / name
                assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256((clean / path).read_bytes()).digest(), path
    for stem in ("effects.csv", "costs.csv", "seeds.csv", "replay.json"):
        path = OUT / ("pendulum_observer_" + stem)
        assert path.read_bytes() == (clean / path).read_bytes(), path
    record = dict(replanned_rows=len(outcomes(RAW)), independently_refitted_checkpoints=2*len(SEEDS),
                  identical_numeric_training_epochs=2*len(SEEDS)*60, identical_summaries=4)
    (OUT / "pendulum_observer_clean.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "run", "stats", "audit", "compare"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--clean", type=Path)
    args = p.parse_args()
    if args.mode == "train":
        fit_all(args.workers)
    elif args.mode == "run":
        evaluate(args.workers)
    elif args.mode == "stats":
        statistics()
    elif args.mode == "audit":
        audit()
    else:
        if args.clean is None:
            p.error("compare requires --clean")
        compare(args.clean)
