"""Bound the value of four-inlet alignment from lower-order calibration tables."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from aquifer_commission import plates
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, FREE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from spe10_commission_ablation import grade
from spe10_commission import M, PLATES, TEST, TRAIN, assemble_plate, choose, fields, network, table


def placement_value(terms, groups, n):
    by_start = {g[0]: len(g) for g in groups}
    reward = 0
    i, prev = 0, FREE
    while i < M:
        kind = by_start.get(i, FREE)
        reward += terms[i, prev, kind]
        i, prev = i + max(1, kind), kind
    return 3 * reward - 2 * n * len(groups)


def analyze(site, section, nets):
    scores = []
    for net in nets:
        p, q = flow(net)
        scores.append(LocalScore(q, p / net[-1], PRIMARY))
    n = len(scores)
    # The oracle table is used only to validate the certificate afterwards.
    full = sum(table(s, range(M - 1)) for s in scores)
    base = sum(table(s, range(M - 1), include_four=False) for s in scores)
    low, high = base.copy(), base.copy()
    for i in range(2, M - 1):
        # Only pair marginals are released here. Attach the known pressure
        # threshold to the right-hand pair. Sorting discards state identifiers.
        left = np.sort([s.block(i - 2, DOUBLE)[0][1] for s in scores])
        right = sorted((s.block(i, DOUBLE)[0][1], s.pass_energy) for s in scores)
        energy, threshold = np.array(right).T
        event = (left[:, None] + energy < threshold).astype(int)
        for terms, maximize in ((low, False), (high, True)):
            a, b = linear_sum_assignment(event, maximize=maximize)
            terms[i, DOUBLE, DOUBLE] += event[a, b].sum()
    assert np.all(low[2:M-1, DOUBLE, DOUBLE] <= full[2:M-1, DOUBLE, DOUBLE])
    assert np.all(full[2:M-1, DOUBLE, DOUBLE] <= high[2:M-1, DOUBLE, DOUBLE])
    select = lambda t: choose(t, n, (SINGLE, DOUBLE))
    oracle = select(full)
    rows = []
    lower_choice = select(low)
    for name, incumbent in (("omit-crossing", select(base)), ("lower-bound", lower_choice)):
        # Common crossings cancel exactly in a difference of layout utilities.
        favorable = high.copy()
        for left, right in zip(incumbent, incumbent[1:]):
            if len(left) == len(right) == 2 and left[-1] + 1 == right[0]:
                i = right[0]
                favorable[i, DOUBLE, DOUBLE] = low[i, DOUBLE, DOUBLE]
        bound = placement_value(favorable, select(favorable), n) - placement_value(low, incumbent, n)
        # Difference includes the price of the chosen number of reports.
        gap = placement_value(full, oracle, n) - placement_value(full, incumbent, n)
        assert 0 <= gap <= bound
        rows.append((site, section, name, len(incumbent), int(incumbent == oracle), gap/(2*n),
                     bound/(2*n), "|".join(",".join(map(str, g)) for g in incumbent)))
    return rows, lower_choice


def run(archive, out):
    raw = fields(archive)
    rows, outcomes = [], []
    with (ROOT / "spe10-commission-pressure.csv").open() as f:
        truth = {(int(x["layer"]), x["banks"], int(x["inlet"])): int(x["truth"])
                 for x in csv.DictReader(f) if x["rule"] == "zero"}
    for plate in PLATES:
        certificates, layout = analyze("SPE10", plate[0], (network(raw, plate, b) for b in TRAIN))
        rows.extend(certificates)
        for banks in TEST:
            bank = "-".join(map(str, banks))
            net = network(raw, plate, banks)
            p, q = flow(net)
            labels = np.array([truth[plate[0], bank, j] for j in range(M - 1)])
            lo, hi = grade(layout, p, q, labels, net[-1])
            outcomes.append((plate[0], bank, len(layout), lo, hi))
    for site, name, gx, gy in plates():
        certificates, _ = analyze(site, name, (assemble_plate(gx, gy, b) for b in TRAIN))
        rows.extend(certificates)
    write_rows(out / "commission-information.csv",
               "site section method meters matches_full actual_regret regret_upper layout", rows)
    write_rows(out / "commission-information-holdout.csv", "layer banks meters guaranteed witnessed", outcomes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=ROOT)
    args = p.parse_args()
    run(args.archive, args.output)
