"""Remove only the four-inlet placement reward; grade on the opened SPE10 holdout."""

import argparse
import csv
import json
from itertools import islice, product
from pathlib import Path

import numpy as np

from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, FREE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from saigup_meter_error import PairEnvelope, bounds, decisions
from spe10_commission import M, PLATES, TEST, TRAIN, choose, fields, network, table


def reward(score, groups, omit_crossing):
    """Independent block-by-block check for the censored placement objective."""
    result = score.count(groups)
    if omit_crossing:
        for left, right in zip(groups, groups[1:]):
            if len(left) == len(right) == 2 and left[-1] + 1 == right[0]:
                a, _ = score.block(left[0], DOUBLE)
                b, _ = score.block(right[0], DOUBLE)
                result -= score.decided(a[0] + b[0], a[1] + b[1])
    return result


def grade(groups, p, q, labels, r):
    decoder = PairEnvelope(M, groups)
    values = np.array([q[list(g)].sum() for g in groups])
    params = (p, r, p + 2 * r / M**2)
    guaranteed = decisions(decoder, *bounds(values, PRIMARY, "relative", True), *params)[0]
    assert np.all((guaranteed == 0) | (guaranteed == labels))
    lower = np.count_nonzero(guaranteed)
    best = M
    # A common admissible report attaining the lower bound proves sharpness.
    # Stream the candidates so expanded direct layouts do not need exponential memory.
    for signs in ([(0,) * len(groups), (-1,) * len(groups), (1,) * len(groups)],
                  product((-1, 1), repeat=len(groups))):
        candidates = iter(signs)
        while batch := list(islice(candidates, 128)):
            reports = values * (1 + PRIMARY * np.asarray(batch))
            verdict = decisions(decoder, *bounds(reports, PRIMARY, "relative", False), *params)
            assert np.all((verdict == 0) | (verdict == labels))
            best = min(best, np.count_nonzero(verdict, axis=1).min())
            if best == lower:
                return lower, best
    return lower, best


def run(archive, out):
    raw = fields(archive)
    locked = json.loads((ROOT / "spe10-commission-lock.json").read_text())
    with (ROOT / "spe10-commission-pressure.csv").open() as f:
        truth = {(int(x["layer"]), x["banks"], int(x["inlet"])): int(x["truth"])
                 for x in csv.DictReader(f) if x["rule"] == "zero"}
    rows = []
    for plate, record in zip(PLATES, locked, strict=True):
        assert list(plate) == record["plate"]
        profiles = []
        for banks in TRAIN:
            net = network(raw, plate, banks)
            p, q = flow(net)
            profiles.append(LocalScore(q, p / net[-1], PRIMARY))
        full = sum(table(s, range(M - 1)) for s in profiles)
        reduced = full.copy()
        # An unmeasured neighbor beside a pair cannot certify its crossing.
        # Copying this entry retains the pair's separate internal target.
        reduced[:, DOUBLE, DOUBLE] = full[:, FREE, DOUBLE]
        plans = {}
        for name, terms in (("dense", full), ("omit-crossing", reduced)):
            groups = choose(terms, len(TRAIN), (SINGLE, DOUBLE))
            all_score = sum(reward(s, groups, False) for s in profiles)
            used_score = sum(reward(s, groups, name == "omit-crossing") for s in profiles)
            kinds = {g[0]: len(g) for g in groups}
            i, prev, score = 0, FREE, 0
            while i < M:
                k = kinds.get(i, FREE)
                score += terms[i, prev, k]
                i, prev = i + max(1, k), k
            assert score == used_score
            plans[name] = (groups, all_score, used_score)
        groups = plans["dense"][0]
        assert [list(g) for g in groups] == record["rules"]["dense"]["meters"]
        for name in ("dense", "sparse"):
            groups = record["rules"][name]["meters"]
            direct = tuple((i,) for group in groups for i in group)
            plans[name + "-constituents"] = (direct, None, None)
        for banks in TEST:
            net = network(raw, plate, banks)
            p, q = flow(net)
            bank = "-".join(map(str, banks))
            labels = np.array([truth[plate[0], bank, j] for j in range(M - 1)])
            for name, (groups, total, used) in plans.items():
                lo, hi = grade(groups, p, q, labels, net[-1])
                rows.append((plate[0], bank, name, len(groups), lo, hi, total, used,
                             "|".join(",".join(map(str, g)) for g in groups)))
    write_rows(out, "layer banks rule reports guaranteed witnessed full_train_score used_train_score meters", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "spe10-commission-ablation.csv")
    args = parser.parse_args()
    run(args.archive, args.output)
