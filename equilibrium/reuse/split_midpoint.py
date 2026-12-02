"""Check midpoint layouts using only archived prefixes of the original purchases."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from paid_split import (
    KINDS,
    M,
    PRIMARY,
    REGRET_LIMIT,
    ROOT,
    TARGETS,
    TEST,
    TRAIN,
    LocalScore,
    Record,
    choose,
    decision,
    flow,
    grade,
    path_table,
    placement_value,
    study_plates,
    table,
    write_rows,
)


def load_purchases(path):
    rounds = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (row["layer"], row["method"], int(row["round"]))
            rounds[key].append((int(row["calibration_index"]), int(row["pair"]), float(row["left_read"])))
    return rounds


def check_record_extremes():
    # Independent point calculations inside purchased intervals. Keep total mass fixed
    # in each pair so even extreme redistributions are feasible with total unit flow.
    rng = np.random.default_rng(3521)
    q = rng.dirichlet(np.ones(M), size=12)
    ratios = np.full(len(q), 1.25)
    sums = q[:, ::2] + q[:, 1::2]
    z = sums * (1 + PRIMARY * rng.uniform(-1, 1, sums.shape))
    read = q[:, ::2] * (1 + PRIMARY * rng.uniform(-1, 1, sums.shape))
    read[rng.random(sums.shape) < 0.6] = np.nan
    rec = Record.from_sums(z, read, ratios)
    low, high = rec.indicators()
    for w in (0, 1, rng.random(sums.shape)):
        candidate = np.empty_like(q)
        left_hi = np.minimum(sums, rec.upper[:, ::2])
        candidate[:, ::2] = (1 - w) * rec.lower[:, ::2] + w * left_hi
        candidate[:, 1::2] = sums - candidate[:, ::2]
        assert np.all(candidate >= 0) and np.allclose(candidate.sum(axis=1), 1)
        for j, x in enumerate(candidate):
            exact = table(LocalScore(x, ratios[j], PRIMARY), TARGETS)
            assert np.all(path_table(low[j]) <= exact) and np.all(exact <= path_table(high[j]))
            scalar = Record(
                x[None], x[None], (x[:-1] + x[1:])[None], (x[:-1] + x[1:])[None], ratios[j : j + 1]
            )
            point_low, point_high = scalar.indicators()
            np.testing.assert_array_equal(point_low, point_high)
            np.testing.assert_array_equal(path_table(point_low[0]), exact)
            assert np.all(low[j] <= point_low[0]) and np.all(point_low[0] <= high[j])


def run(archive, family, out, source):
    check_record_extremes()
    prefix = "targeted-split-" + family.lower()
    paid = load_purchases(source / (prefix + "-purchases.csv"))
    published = json.loads((source / (prefix + "-lock.json")).read_text())
    with (source / (prefix + "-pressures.csv")).open() as f:
        outcomes = {(r["layer"], r["banks"], int(r["target"])): int(r["label"]) for r in csv.DictReader(f)}
    checks, results = [], []
    for (plate, make), item in zip(study_plates(archive, family), published, strict=True):
        assert list(plate) == item["plate"]
        name = str(plate[0])
        shares, ratios = [], []
        for banks in TRAIN:
            net = make(banks)
            p, q = flow(net)
            shares.append(q)
            ratios.append(p / net[-1])
        q, ratios = np.asarray(shares), np.asarray(ratios)
        n = len(q)
        sign = (-1.0) ** (np.arange(n)[:, None] + np.arange(M // 2))
        totals = (q[:, ::2] + q[:, 1::2]) * (1 + PRIMARY * sign)
        oracle = sum(table(LocalScore(x, p, PRIMARY), TARGETS) for x, p in zip(q, ratios, strict=True))
        opt = placement_value(oracle, choose(oracle, n, KINDS), n)
        layouts = {}
        for method in ("targeted", "static"):
            bought = np.full_like(totals, np.nan)
            registered = item["rules"][method]
            max_round = (registered["setup"] - totals.size - n) // 12
            for step in range(max_round + 1):
                for s, g, y in paid[name, method, step]:
                    assert np.isnan(bought[s, g])
                    bought[s, g] = y
                    np.testing.assert_allclose(
                        y, q[s, 2 * g] * (1 - PRIMARY * sign[s, g]), rtol=1e-14, atol=0
                    )
                rec = Record.from_sums(totals, bought, ratios)
                low, high = rec.indicators()
                layout, bound, _, _ = decision(low, high, midpoint=True)
                if bound <= REGRET_LIMIT or step == max_round:
                    setup = int(n + totals.size + np.isfinite(bought).sum())
                    actual = (opt - placement_value(oracle, layout, n)) / (2 * n)
                    assert 0 <= actual <= bound + 1e-10 and setup <= registered["setup"]
                    layouts[method] = layout
                    checks.append(
                        (
                            name,
                            method,
                            setup,
                            registered["setup"],
                            bound,
                            registered["bound"],
                            actual,
                            int(bound <= REGRET_LIMIT),
                            "|".join(",".join(map(str, g)) for g in layout),
                        )
                    )
                    break
        for banks in TEST:
            net = make(banks)
            p, q = flow(net)
            bank = "-".join(map(str, banks))
            labels = np.array([outcomes[name, bank, j] for j in TARGETS])
            for method, layout in layouts.items():
                lo, hi = grade(layout, p, q, labels, net[-1])
                results.append((name, bank, method, len(layout), lo, hi))
    write_rows(
        out / (prefix + "-midpoint.csv"),
        "layer transcript setup original_setup regret_upper original_upper actual_regret certified meters",
        checks,
    )
    write_rows(
        out / (prefix + "-midpoint-grades.csv"),
        "layer banks transcript meters guaranteed witnessed",
        results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("SPE10", "Herten", "Descalvado"))
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=ROOT)
    args = p.parse_args()
    run(args.archive, args.family, args.output, args.source)
