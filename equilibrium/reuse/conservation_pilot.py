"""Compare local and conservation-aware placement with one exact pilot profile."""

import argparse
from collections import defaultdict
import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from conservation_holdout import FAMILIES, KINDS, TARGETS, frozen_sections
from conservation_placement import cost_twice, mass_proposals, panel, projected, select_layout
from saigup_inlet import ROOT
from saigup_layout_transfer import PRIMARY, LocalScore, write_rows
from spe10_commission import M, TEST, TRAIN, choose, table
from spe10_commission_ablation import grade


def sections(archive, *, references):
    for cohort in ("original", "paid"):
        for family in FAMILIES:
            for name, make_net, dense, truth, _ in frozen_sections(archive, cohort, family, references=references):
                yield cohort, family, name, make_net, dense["dense"], truth


def lock(archive, out):
    records = []
    for cohort, family, name, make_net, _, _ in sections(archive, references=False):
        p, q, r = panel(make_net, TRAIN)
        pilots = []
        for i in range(len(TRAIN)):
            score = LocalScore(q[i], p[i] / r[i], PRIMARY)
            local = choose(table(score, TARGETS), 1, KINDS)
            proposals = {local, *mass_proposals(score)}
            costs = {
                g: cost_twice(g, projected(g, p[i:i+1], q[i:i+1], r[i:i+1])[0]) for g in proposals
            }
            pilots.append((local, select_layout(costs)))
        records.append((cohort, family, name, pilots))
    (out / "conservation-pilot-lock.json").write_text(json.dumps(records, separators=(",", ":")) + "\n")


def evaluate(archive, out):
    lock_file = out / "conservation-pilot-lock.json"
    records = json.loads(lock_file.read_text())
    prior = {}
    with (out / "conservation-placement-sections.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["cohort"], row["family"], row["section"]
            prior[key] = int(2 * float(row["selected_holdout"]))
    rows = []
    costs = defaultdict(lambda: np.zeros((2, len(TRAIN)), dtype=int))
    dense_costs = defaultdict(lambda: np.zeros(3, dtype=int))
    for (cohort, family, name, make_net, dense, truth), record in zip(
        sections(archive, references=True), records, strict=True
    ):
        assert [cohort, family, name] == record[:3]
        p, q, r = panel(make_net, TEST)
        bank_names = ["-".join(map(str, banks)) for banks in TEST]
        refs = np.array([[truth[name, bank][j] for j in TARGETS] for bank in bank_names])
        labels = refs[:, :, 0]
        caps = p + 2 * r / M**2
        np.testing.assert_allclose(np.broadcast_to(caps[:, None], labels.shape), refs[:, :, 2], rtol=2e-8)
        candidates = [tuple(map(tuple, g)) for pair in record[3] for g in pair]
        cache = {}
        for layout in sorted({dense, *candidates}):
            decoded = projected(layout, p, q, r)[0]
            assert np.all((decoded == 0) | (decoded == labels))
            ranges = [grade(layout, p[i], q[i], labels[i], r[i]) for i in range(len(TEST))]
            guaranteed = int(np.count_nonzero(decoded))
            actual_worst = sum(upper for _, upper in ranges)
            assert guaranteed == sum(lower for lower, _ in ranges)
            cache[layout] = cost_twice(layout, decoded), guaranteed, actual_worst
        dense_cost = cache[dense][0]
        dense_costs[cohort, family] += np.array([dense_cost, prior.get((cohort, family, name), dense_cost), 1])
        for i, layout in enumerate(candidates):
            index, decoder = divmod(i, 2)
            cost, guaranteed, actual_worst = cache[layout]
            costs[cohort, family][decoder, index] += cost
            rows.append((cohort, family, name, index, ("local", "conservation")[decoder], len(layout),
                         guaranteed, actual_worst, cost / 2))
    write_rows(out / "conservation-pilot-sections.csv",
               "cohort family section pilot decoder meters guaranteed witnessed holdout_cost", rows)
    summary = []
    for (cohort, family), (local, conservation) in costs.items():
        dense, augmented, count = map(int, dense_costs[cohort, family])
        mean_local = Fraction(int(local.sum()), 2 * len(TRAIN))
        mean_conservation = Fraction(int(conservation.sum()), 2 * len(TRAIN))
        summary.append((
            cohort, family, count, dense / 2, augmented / 2, count * 25, count * 600,
            local[0] / 2, conservation[0] / 2, str(mean_local), str(mean_conservation),
            (local - conservation).min() / 2, (local - conservation).max() / 2,
            int(np.count_nonzero(local > conservation)), int(np.count_nonzero(local < conservation)),
        ))
    write_rows(out / "conservation-pilot-families.csv",
               "cohort family sections dense_local dense_conservation pilot_setup dense_setup first_pilot_local "
               "first_pilot_conservation uniform_pilot_local uniform_pilot_conservation "
               "pilot_cost_saving_min pilot_cost_saving_max pilot_cost_win pilot_cost_loss", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "grade"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    (lock if args.mode == "lock" else evaluate)(args.archive, args.output)
