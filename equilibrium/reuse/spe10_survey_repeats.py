"""Compare equal-cost commissioning designs on the frozen operating catalogue."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from spe10_commission import M, PLATES, TRAIN, TEST, SEGMENTS, choose, fields, network, table
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from saigup_meter_error import PairEnvelope, bounds, decisions, worst_report


def check_layout(groups, pressures, shares, r, labels):
    values = (
        np.stack([shares[:, list(g)].sum(axis=1) for g in groups], axis=1)
        if groups
        else np.empty((len(shares), 0))
    )
    decoder = PairEnvelope(M, groups)
    caps = pressures + 2 * r / M**2
    p = pressures[:, None]
    uniform = decisions(decoder, *bounds(values, PRIMARY, "relative", True), p, r, caps[:, None])
    centered = decisions(decoder, *bounds(values, PRIMARY, "relative", False), p, r, caps[:, None])
    assert np.all((uniform == 0) | (uniform == labels)) and np.all((centered == 0) | (centered == labels))
    counts = np.count_nonzero(uniform, axis=1)
    attained = np.count_nonzero(centered, axis=1)
    for i in np.flatnonzero(attained != counts):
        _, attained[i], _ = worst_report(values[i], decoder, (pressures[i], r, caps[i]), "relative", PRIMARY)
    return sum(counts), sum(attained)


def run(archive, out):
    raw = fields(archive)
    with (ROOT / "spe10-commission-pressure.csv").open() as f:
        truths = {
            (int(x["layer"]), x["banks"], int(x["inlet"])): int(x["truth"])
            for x in csv.DictReader(f)
            if x["rule"] == "zero"
        }
    rand = [np.random.default_rng(s) for s in np.random.SeedSequence(48071).spawn(128)]
    rows = []
    windows = [set((start + j) % M for j in range(13)) for start in range(M)]
    targets = [
        [j for j in range(M - 1) if {(j + d) % M for d in (-1, 0, 1, 2)} <= window] for window in windows
    ]
    assert set(Counter(j for group in targets for j in group).values()) == {10}
    for plate in PLATES:
        split, whole, last = [], [], []
        for banks in TRAIN:
            net = network(raw, plate, banks)
            p, q = flow(net)
            score = LocalScore(q, p / net[-1], PRIMARY)
            # Sum only indicators whose entire neighborhood is observed.
            single = np.array([table(score, [j]) for j in range(M - 1)])
            split.append([single[list(seg)].sum(axis=0) for seg in SEGMENTS])
            whole.append(single.sum(axis=0))
            last.append([single[js].sum(axis=0) for js in targets])
        split, whole, last = map(np.asarray, (split, whole, last))
        np.testing.assert_array_equal(last.sum(axis=1), 10 * whole)
        np.testing.assert_array_equal(split.sum(axis=1), whole)
        qs, ps, ys = [], [], []
        for banks in TEST:
            net = network(raw, plate, banks)
            p, q = flow(net)
            ps.append(p)
            qs.append(q)
            ys.append([truths[plate[0], "-".join(map(str, banks)), j] for j in range(M - 1)])
        qs, ps, ys = map(np.asarray, (qs, ps, ys))
        cache = {}
        for index, rng in enumerate(rand):
            labels = rng.permutation(np.repeat(np.arange(3), 8))
            ordering = rng.permutation(len(TRAIN))
            extra = last[ordering[10], rng.integers(M)]
            segmented = 3 * split[np.arange(len(TRAIN)), labels].sum(axis=0)
            # Multiply numerator and denominator by five to keep ties exact.
            alternative = 5 * whole[ordering[:10]].sum(axis=0) + 12 * extra
            for name, arr, weight in (("segmented", segmented, 24), ("ten-plus-partial", alternative, 55)):
                groups = choose(arr, weight, (SINGLE, DOUBLE))
                if groups not in cache:
                    cache[groups] = check_layout(groups, ps, qs, net[-1], ys)
                min_count, max_count = cache[groups]
                rows.append(
                    (
                        index,
                        plate[0],
                        name,
                        len(groups),
                        min_count,
                        max_count,
                        len(TEST) * len(groups) + 1.5 * (len(TEST) * (M - 1) - min_count),
                        "|".join(",".join(map(str, g)) for g in groups),
                    )
                )
    write_rows(out, "draw plate survey meters guaranteed witnessed online_cost_upper layout", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "spe10-survey-repeats.csv")
    args = p.parse_args()
    run(args.archive, args.output)
