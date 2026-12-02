"""Test a single mass-coverage placement rule with the existing decoder."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from conservation_holdout import (
    ERROR_FACTOR, FAMILIES, KINDS, MARGIN, TARGETS, frozen_sections, local_verdicts, max_coverage,
)
from saigup_inlet import ROOT
from saigup_layout_transfer import PRIMARY, LocalScore, flow, optimize_path, write_rows
from saigup_meter_error import PairEnvelope, bounds, decisions
from spe10_commission import M, TEST, TRAIN
from spe10_commission_ablation import grade


def sections(archive, selected, *, references):
    for cohort in ("original", "paid"):
        for family in FAMILIES:
            for name, make_net, layouts, truth, _ in frozen_sections(archive, cohort, family, references=references):
                if (cohort, family, name) in selected:
                    yield (cohort, family, name), make_net, layouts["dense"], truth


def panel(make_net, schedule):
    pressures, shares, resistances = [], [], []
    for banks in schedule:
        net = make_net(banks)
        p, q = flow(net)
        pressures.append(p)
        shares.append(q)
        resistances.append(net[-1])
    return np.array(pressures), np.array(shares), np.array(resistances)


def projected(layout, pressure, shares, resistance):
    values = np.stack([shares[:, list(g)].sum(axis=1) for g in layout], axis=1) if layout else shares[:, :0]
    envelope = PairEnvelope(M, layout)
    p, r = pressure[:, None], resistance[:, None]
    score = decisions(envelope, *bounds(values, PRIMARY, "relative", True), p, r, p + 2 * r / M**2)
    return score, 1 - values.sum(axis=1) / ERROR_FACTOR


def cost_twice(layout, verdicts):
    return 2 * len(layout) * len(verdicts) + 3 * np.count_nonzero(verdicts == 0)


def mass_proposals(score):
    shares = score.shares
    radius = np.sqrt(score.pass_energy)

    def may_change(mass):
        return mass * ERROR_FACTOR >= 1 - MARGIN or 1 - mass / ERROR_FACTOR <= radius + MARGIN

    if not may_change(max_coverage(shares, 8)):
        return
    for budget in range(1, 9):
        mass, _, layout = optimize_path(M, budget, KINDS, lambda i, _prev, k: sum(shares[i:i+k]))
        if may_change(mass):
            yield layout


def select_layout(costs):
    return min(costs, key=lambda g: (costs[g], len(g), -sum(len(x) == 1 for x in g), g))


def lock(archive, out):
    with (out / "conservation-holdout-sections.csv").open() as f:
        selected = {(r["cohort"], r["family"], r["section"]) for r in csv.DictReader(f)
                    if int(r["unproven_train_settings"])}
    records = []
    for key, make_net, dense, _ in sections(archive, selected, references=False):
        p, q, r = panel(make_net, TRAIN)
        proposals = {dense}
        for pressure, shares, resistance in zip(p, q, r, strict=True):
            proposals.update(mass_proposals(LocalScore(shares, pressure / resistance, PRIMARY)))
        costs = {layout: cost_twice(layout, projected(layout, p, q, r)[0]) for layout in proposals}
        chosen = select_layout(costs)
        local = np.array([local_verdicts(LocalScore(x, h / d, PRIMARY), chosen)
                          for h, x, d in zip(p, q, r, strict=True)])
        records.append(dict(
            cohort=key[0], family=key[1], section=key[2], family_count=len(proposals),
            original=dense, selected=chosen, original_training_cost=costs[dense] / 2,
            selected_training_cost=costs[chosen] / 2, selected_local_training_cost=cost_twice(chosen, local) / 2,
        ))
    assert len(records) == len(selected)
    (out / "conservation-placement-lock.json").write_text(json.dumps(records, indent=1) + "\n")


def evaluate(archive, out):
    records = json.loads((out / "conservation-placement-lock.json").read_text())
    indexed = {(r["cohort"], r["family"], r["section"]): r for r in records}
    rows, changes, summary = [], [], []
    for key, make_net, dense, truth in sections(archive, indexed, references=True):
        record = indexed[key]
        selected = tuple(map(tuple, record["selected"]))
        p, q, r = panel(make_net, TEST)
        banks = ["-".join(map(str, b)) for b in TEST]
        refs = np.array([[truth[key[2], b][j] for j in TARGETS] for b in banks])
        labels, pressures, reference_caps = (refs[:, :, k] for k in range(3))
        caps = p + 2 * r / M**2
        np.testing.assert_allclose(np.broadcast_to(caps[:, None], labels.shape), reference_caps, rtol=2e-8)
        costs = []
        for name, layout in (("original", dense), ("selected", selected)):
            full, residual_upper = projected(layout, p, q, r)
            local = np.array([local_verdicts(LocalScore(x, h / d, PRIMARY), layout)
                              for h, x, d in zip(p, q, r, strict=True)])
            assert np.all((local == 0) | (local == full))
            assert np.all((full == 0) | (full == labels))
            for i, bank in enumerate(banks):
                good = np.count_nonzero(full[i])
                lo, hi = grade(layout, p[i], q[i], labels[i], r[i])
                assert lo == good
                rows.append((*key, name, bank, len(layout), np.count_nonzero(local[i]), good, hi, residual_upper[i]))
                for j in np.flatnonzero(local[i] != full[i]):
                    changes.append((*key, name, bank, j, full[i, j], pressures[i, j], caps[i], residual_upper[i]))
            costs.append(cost_twice(layout, full) / 2)
        summary.append((*key, record["family_count"], int(selected != dense), record["original_training_cost"],
                        record["selected_training_cost"], record["selected_local_training_cost"], *costs))
    write_rows(out / "conservation-placement-sections.csv",
               "cohort family section proposals layout_changed original_train selected_train selected_local_train "
               "original_holdout selected_holdout", summary)
    write_rows(out / "conservation-placement-settings.csv",
               "cohort family section rule banks meters local full witnessed residual_upper", rows)
    write_rows(out / "conservation-placement-differences.csv",
               "cohort family section rule banks target label changed_pressure cap residual_upper", changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "grade"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    (lock if args.mode == "lock" else evaluate)(args.archive, args.output)
