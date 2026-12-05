"""Minimize interval regret by grouping layouts by their uncertain crossings."""

import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from commission_information import placement_value
from conservation_holdout import archived
from overlap_regret import sections, worst_regret
from precision_placement import reference_panel
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, FREE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from spe10_commission import M, TEST, TRAIN, choose, table
from spe10_commission_ablation import grade


VARIANTS = ("unconditional", "pressure-code", "overlap-codes")
RULES = ("lower", "midpoint", "minimax")
KINDS = (SINGLE, DOUBLE)
SHIFT = tuple(sorted({
    tuple(sorted((j+k) % 8 for j in base)) for base in ((0, 1, 2, 3), (0, 1, 3, 5)) for k in range(8)
}))
assert len(SHIFT) == 16


def signature_optima(terms, count, positions, max_meters):
    size = len(terms)
    bits = {i: 1 << j for j, i in enumerate(positions)}
    states = [dict() for _ in range(size+1)]
    states[0][FREE, 0, 0] = (0, 0, ())
    for i in range(size):
        for (previous, meters, mask), (cost, direct, groups) in states[i].items():
            for kind in (FREE, *KINDS):
                width = max(1, kind)
                nxt = i + width
                new_meters = meters + bool(kind)
                if nxt > size or new_meters > max_meters:
                    continue
                used = bits.get(i, 0) if previous == kind == DOUBLE else 0
                new_groups = groups + (tuple(range(i, nxt)),) if kind else groups
                rank = (cost + 2 * count * bool(kind) - 3 * int(terms[i, previous, kind]),
                        direct - (kind == SINGLE), new_groups)
                state = kind, new_meters, mask | used
                old = states[nxt].get(state)
                if old is None or rank < old:
                    states[nxt][state] = rank
    best = {}
    for (_, meters, mask), (cost, direct, groups) in states[-1].items():
        rank = cost, meters, direct, groups
        if mask not in best or rank < best[mask]:
            best[mask] = rank
    return best


def subset_worst(values, widths):
    """Maximize competing utility for each incumbent mask, one bit at a time."""
    result = values.copy()
    for j, width in enumerate(widths):
        blocks = result.reshape(-1, 2, 1 << j)
        absent = blocks[:, 0, :].copy()
        present = blocks[:, 1, :].copy()
        blocks[:, 0, :] = np.maximum(absent, present + width)
        blocks[:, 1, :] = np.maximum(absent, present)
    return result


def select_minimax(low, high, count, max_meters=8):
    difference = high - low
    positions = np.flatnonzero(difference[:, DOUBLE, DOUBLE])
    assert np.count_nonzero(difference) == len(positions) and np.all(difference >= 0)
    widths = 3 * difference[positions, DOUBLE, DOUBLE]
    best = signature_optima(low, count, positions, max_meters)
    values = np.full(1 << len(widths), -np.inf)
    for mask, (negative_utility, _, _, _) in best.items():
        values[mask] = -negative_utility
    worst = subset_worst(values, widths)
    weights = np.zeros(1, dtype=int)
    for width in widths:
        weights = np.r_[weights, weights + width]
    mask = min(best, key=lambda s: (
        worst[s] - values[s], -(2 * values[s] + weights[s]), *best[s][1:],
    ))
    return best[mask][-1], (worst[mask] - values[mask]) / (2 * count), len(best)


def enumerate_layouts(size, max_meters):
    def visit(i, remaining, chosen):
        if i == size:
            yield chosen
            return
        yield from visit(i+1, remaining, chosen)
        if remaining:
            for width in KINDS:
                if i+width <= size:
                    yield from visit(i+width, remaining-1, chosen + (tuple(range(i, i+width)),))
    return list(visit(0, max_meters, ()))


def check_exhaustive():
    rng = np.random.default_rng(20261205)
    for size in range(4, 10):
        low = rng.integers(0, 6, (size, 3, 3))
        high = low.copy()
        widths = rng.integers(0, 4, size-3)
        high[2:size-1, DOUBLE, DOUBLE] += widths
        vertices = np.array(list(product((0, 1), repeat=len(widths))))
        for budget in range(5):
            layouts = enumerate_layouts(size, budget)
            outcome = []
            for layout in layouts:
                group_size = {g[0]: len(g) for g in layout}
                prev, index, base = FREE, 0, -20 * len(layout)
                extra = np.zeros_like(widths)
                while index < size:
                    current = group_size.get(index, FREE)
                    base += 3 * low[index, prev, current]
                    if prev == current == DOUBLE:
                        extra[index-2] = 3 * widths[index-2]
                    index, prev = index + max(1, current), current
                outcome.append(base + (vertices @ extra))
            utilities = np.array(outcome)
            regret = (utilities.max(axis=0) - utilities).max(axis=1)
            best = min(range(len(layouts)), key=lambda i: (
                regret[i], -utilities[i].mean(), len(layouts[i]),
                -sum(len(g) == 1 for g in layouts[i]), layouts[i],
            ))
            layout, result, _ = select_minimax(low, high, 10, budget)
            assert layout == layouts[best] and result == regret[best] / 20


def load_intervals():
    saved = defaultdict(dict)
    with (ROOT / "overlap-regret-crossings.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["cohort"], row["family"], row["section"], row["tag"]
            saved[key][int(row["boundary"])] = int(row["pass_lower"]), int(row["pass_upper"])
    return saved


def lock(archive, out):
    check_exhaustive()
    partial_intervals = load_intervals()
    records, summary = [], []
    n = len(TRAIN)
    for cohort, family, section, make_net in sections(archive):
        key = cohort, family, section
        scores = []
        for banks in TRAIN:
            net = make_net(banks)
            p, q = flow(net)
            scores.append(LocalScore(q, p / net[-1], PRIMARY))
        known = sum(table(s, range(M-1), include_four=False) for s in scores)
        blocks = {}
        for variant in VARIANTS:
            lo, hi = known.copy(), known.copy()
            for i, (a, b) in partial_intervals[(*key, variant)].items():
                lo[i, DOUBLE, DOUBLE] += a
                hi[i, DOUBLE, DOUBLE] += b
            proposed, bound, n_subsets = select_minimax(lo, hi, n)
            assert worst_regret(lo, hi, proposed, n) == bound
            midpoint = choose(lo + hi, 2*n, KINDS)
            lower = choose(lo, n, KINDS)
            blocks[variant] = (
                (lower, midpoint, proposed),
                (worst_regret(lo, hi, lower, n), worst_regret(lo, hi, midpoint, n), bound),
                np.count_nonzero(hi - lo),
                n_subsets,
            )
        full = sum(table(s, range(M-1)) for s in scores)
        oracle = choose(full, n, KINDS)
        archived_layout = blocks["unconditional"][0][0]
        optimum = placement_value(full, oracle, n)
        plans = {"archived": archived_layout, "full-calibration": oracle}
        for variant, (layouts, bounds, n_uncertain, n_subsets) in blocks.items():
            for rule, layout, bound in zip(RULES, layouts, bounds, strict=True):
                regret = (optimum - placement_value(full, layout, n)) / (2 * n)
                assert 0 <= regret <= bound and bounds[-1] <= bound
                plans[f"{variant}-{rule}"] = layout
                summary.append((*key, variant, rule, n_uncertain, n_subsets, regret, bound, len(layout),
                                "|".join(",".join(map(str, g)) for g in layout)))
        records.append((*key, plans))
    (out / "sparse-regret-selection-lock.json").write_text(json.dumps(records, separators=(",", ":")) + "\n")
    write_rows(out / "sparse-regret-selection-calibration.csv",
               "cohort family section information rule ambiguous_crossings feasible_subsets actual_regret "
               "regret_bound meter_count layout", summary)


def archived_labels():
    refs = {}
    for family in ("SPE10", "Herten", "Descalvado"):
        prefix = "spe10-commission" if family == "SPE10" else "aquifer-commission"
        cases, _ = archived(prefix, "original", family)
        refs.update({("original", family, *key): r for key, r in cases.items()})
    with (ROOT / "precision-placement-pressure.csv").open() as f:
        for row in csv.DictReader(f):
            key = ("new-window", row["family"], row["section"],
                   "-".join(row[k] for k in ("bank1", "bank2", "bank3")))
            refs.setdefault(key, {})[int(row["target"])] = (
                int(row["label"]), float(row["pressure_head"]), float(row["cap"]),
            )
    return refs


def evaluate(archive, out):
    lock_data = json.loads((out / "sparse-regret-selection-lock.json").read_text())
    previous = archived_labels()
    rows, fresh, totals = [], [], defaultdict(lambda: np.zeros(2, dtype=int))
    for record, data in zip(lock_data, sections(archive), strict=True):
        cohort, family, section, make_net = data
        key = cohort, family, section
        assert list(key) == record[:3]
        shifted_p, shifted_q, shifted_r, shifted_ref, shifted_labels, shifted_cap = reference_panel(make_net, SHIFT)
        for subset, schedule in (("three-bank", TEST), ("four-bank", SHIFT)):
            for i, banks in enumerate(schedule):
                bank = "-".join(map(str, banks))
                if subset == "four-bank":
                    p, q, r, labels = shifted_p[i], shifted_q[i], shifted_r[i], shifted_labels[i]
                    for j in range(M-1):
                        fresh.append((*key, bank, j, *shifted_ref[i,j], shifted_cap[i], labels[j]))
                else:
                    net = make_net(banks)
                    p, q = flow(net)
                    r = net[-1]
                    labels, truth, cap = map(np.array, zip(*(previous[(*key, bank)][j] for j in range(M-1))))
                    np.testing.assert_allclose(p + 2*r/M**2, cap, rtol=2e-8)
                    assert np.array_equal(labels, np.where(truth <= cap, 1, -1))
                cache = {}
                for rule, groups in record[3].items():
                    layout = tuple(map(tuple, groups))
                    if layout not in cache:
                        cache[layout] = grade(layout, p, q, labels, r)
                    guaranteed, witnessed = cache[layout]
                    lower = 2 * len(layout) + 3 * (M-1 - witnessed)
                    upper = 2 * len(layout) + 3 * (M-1 - guaranteed)
                    rows.append((*key, subset, bank, rule, len(layout), guaranteed, witnessed, lower/2, upper/2))
                    totals[family, subset, rule] += [lower, upper]
    write_rows(out / "sparse-regret-selection-holdout.csv",
               "cohort family section holdout banks rule meters guaranteed witnessed online_lower online_upper", rows)
    write_rows(out / "sparse-regret-selection-shift-pressure.csv",
               "cohort family section banks target pressure_head pressure_flow cap label", fresh)
    write_rows(out / "sparse-regret-selection-cost.csv",
               "family holdout rule online_lower online_upper",
               [(*key, a/2, b/2) for key, (a,b) in totals.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "grade"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    (lock if args.mode == "lock" else evaluate)(args.archive, args.output)
