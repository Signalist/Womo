"""Replay local and conservation pressure scoring on the frozen commissions."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path

import numpy as np

from aquifer_commission import plates
from commission_information import placement_value
from paid_split import study_plates
from saigup_inlet import ROOT, fixed_head
from saigup_layout_transfer import DOUBLE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from saigup_meter_error import PairEnvelope, bounds, decisions
from spe10_commission import M, PLATES, TEST, TRAIN, assemble_plate, choose, fields, network, table


FAMILIES = ("SPE10", "Herten", "Descalvado")
KINDS = (SINGLE, DOUBLE)
TARGETS = range(M - 1)
ERROR_FACTOR = (1 + PRIMARY) / (1 - PRIMARY)
MARGIN = 2e-9


def max_coverage(q, budget):
    """Find the largest true mass covered by a disjoint at-most-budget layout."""
    best = np.zeros((len(q) + 2, budget + 1))
    for i in reversed(range(len(q))):
        best[i] = best[i + 1]
        best[i, 1:] = np.maximum(best[i, 1:], q[i] + best[i + 1, :-1])
        if i + 1 < len(q):
            best[i, 1:] = np.maximum(best[i, 1:], q[i] + q[i + 1] + best[i + 2, :-1])
    return best[0, budget]


def local_verdicts(score, groups):
    """Recover the sign of the existing local score for each target."""
    starts = np.arange(M)
    ends = np.tile([0.0, 1.0], (M, 1))
    pair_min = np.zeros(M)
    for group in groups:
        first, kind = group[0], len(group)
        endpoints, _ = score.block(first, kind)
        ends[list(group)] = endpoints
        starts[list(group)] = first
        if kind == DOUBLE:
            pair_min[first] = (score.shares[list(group)].sum() / score.lower_divisor) ** 2 / 2
    lower, upper = (ends[:-1] + ends[1:]).T
    internal = starts[1:] == starts[:-1]
    lower[internal] = pair_min[:-1][internal]
    upper[internal] = ends[:-1, 1][internal]
    verdicts = np.where(upper < score.pass_energy, 1, np.where(lower > score.reject_energy, -1, 0))
    assert np.count_nonzero(verdicts) == score.count(groups)
    return verdicts


def archived(prefix, cohort, family):
    is_original_spe10 = (cohort, family) == ("original", "SPE10")
    outcome_file = "outcomes" if cohort == "original" else "grades"
    pressure_file = "pressure" if cohort == "original" else "pressures"

    def records(name):
        with (ROOT / f"{prefix}-{name}.csv").open() as f:
            for row in csv.DictReader(f):
                if row.get("site", family) == family:
                    yield (row.get("layer", row.get("section")), row["banks"]), row

    cases = {}
    for key, row in records(pressure_file):
        if is_original_spe10 and row["rule"] != "zero":
            continue
        target = int(row.get("inlet", row.get("target")))
        output = (int(row.get("truth", row.get("label"))),
                  float(row.get("fixed_head_pressure", row.get("fixed_head"))), float(row["cap"]))
        cases.setdefault(key, {})[target] = output
    counts = {}
    for key, row in records(outcome_file):
        if is_original_spe10:
            count = int(row["pass"]) + int(row["reject"])
        else:
            count = int(row["guaranteed"])
        counts[(*key, row["rule"])] = count
    return cases, counts


def frozen_sections(archive, cohort, family, *, references=True):
    if cohort == "paid":
        prefix = "targeted-split-" + family.lower()
        sections = study_plates(archive, family)
    elif family == "SPE10":
        prefix = "spe10-commission"
        raw = fields(archive)
        sections = ((plate, partial(network, raw, plate)) for plate in PLATES)
    else:
        prefix = "aquifer-commission"
        sections = (((name,), partial(assemble_plate, gx, gy)) for site, name, gx, gy in plates()
                    if site == family)
    cases, counts = archived(prefix, cohort, family) if references else (None, None)
    locked = json.loads((ROOT / f"{prefix}-lock.json").read_text())
    locked = [row for row in locked if row.get("site", family) == family]
    for (plate, make_net), item in zip(sections, locked, strict=True):
        assert list(plate) == item.get("plate", [item.get("section")])
        config = item["rules"]
        if cohort == "original" and family != "SPE10":
            layouts = {"dense": tuple(map(tuple, config["dense"][1]))}
        else:
            names = ("dense", "targeted") if cohort == "paid" else ("dense",)
            layouts = {name: tuple(map(tuple, config[name]["meters"])) for name in names}
        yield str(plate[0]), make_net, layouts, cases, counts


def calibration_references(net):
    a, b, g, src, m, r = net
    cap = fixed_head(a, b, g, src) + 2 * r / m**2
    changed_pressures = []
    for j in TARGETS:
        changed = g.copy()
        changed[j : j + 2] *= 0.5
        changed_pressures.append(fixed_head(a, b, changed, src))
    pressures = np.array(changed_pressures)
    return np.where(pressures <= cap, 1, -1), pressures, cap


def run(archive, out):
    sections, cases, disagreements = [], [], []
    for cohort in ("original", "paid"):
        for family in FAMILIES:
            for name, make_net, layouts, truth, previous in frozen_sections(archive, cohort, family):
                dense = layouts["dense"]
                decoders = {rule: PairEnvelope(M, groups) for rule, groups in layouts.items()}
                training = []
                train_full = 0
                coverage_failures = np.zeros(2, dtype=int)
                for split, schedule in (("calibration", TRAIN), ("holdout", TEST)):
                    for banks in schedule:
                        bank = "-".join(map(str, banks))
                        net = make_net(banks)
                        p, q = flow(net)
                        r = net[-1]
                        cap = p + 2 * r / M**2
                        score = LocalScore(q, p / r, PRIMARY)
                        assert score.pass_energy > 0
                        maximum = max_coverage(q, 8)
                        unread = 1 - maximum / ERROR_FACTOR
                        radius = np.sqrt(score.pass_energy)
                        tight = maximum * ERROR_FACTOR < 1 - MARGIN
                        sufficient = tight and unread > radius + MARGIN
                        if split == "calibration":
                            training.append((sufficient, table(score, TARGETS)))
                            coverage_failures[0] += not sufficient
                            labels, pressures, cap_ref = calibration_references(net)
                        else:
                            references = [truth[name, bank][j] for j in TARGETS]
                            labels, pressures, cap_ref = map(np.asarray, zip(*references, strict=True))
                            coverage_failures[1] += not sufficient
                        np.testing.assert_allclose(cap, cap_ref, rtol=2e-8)
                        assert np.array_equal(labels, np.where(pressures <= cap_ref, 1, -1))
                        for rule, groups in layouts.items():
                            values = np.array([q[list(g)].sum() for g in groups])
                            lower, upper = bounds(values, PRIMARY, "relative", True)
                            local = local_verdicts(score, groups)
                            full = decisions(decoders[rule], lower, upper, p, r, cap)[0]
                            assert np.all((local == 0) | (local == full))
                            assert np.all((full == 0) | (full == labels))
                            difference = np.flatnonzero(local != full)
                            if sufficient:
                                assert not len(difference)
                            local_counts = np.count_nonzero(local == 1), np.count_nonzero(local == -1)
                            full_counts = np.count_nonzero(full == 1), np.count_nonzero(full == -1)
                            if split == "calibration" and rule == "dense":
                                train_full += sum(full_counts)
                            if split == "holdout":
                                assert sum(full_counts) == previous[name, bank, rule]
                            row = (cohort, family, name, split, bank, rule, len(groups))
                            mass = (1 - values.sum(), 1 - upper.sum(), 1 - lower.sum())
                            cases.append((*row, *local_counts, *full_counts, int(sufficient), unread, radius, *mass))
                            for j in difference:
                                disagreements.append(
                                    (*row, j, local[j], full[j], labels[j], pressures[j], cap, *mass)
                                )
                n = len(TRAIN)
                local_terms = sum(terms for _, terms in training)
                local_optimum = choose(local_terms, n, KINDS)
                strong = sum((terms for result, terms in training if result), np.zeros_like(local_terms))
                upper = placement_value(strong, choose(strong, n, KINDS), n) + 3 * (M - 1) * coverage_failures[0]
                feasible = 3 * train_full - 2 * n * len(dense)
                assert upper >= feasible
                sections.append((cohort, family, name, *coverage_failures, int(dense == local_optimum),
                                 (upper - feasible) / (2 * n)))
    write_rows(out / "conservation-holdout-sections.csv",
               "cohort family section unproven_train_settings unproven_test_settings "
               "dense_matches_local_optimum dense_global_gap_upper", sections)
    write_rows(out / "conservation-holdout-settings.csv",
               "cohort family section split banks rule meters local_pass local_reject full_pass full_reject "
               "all_layouts_proven min_unread_upper pass_radius true_residual residual_lower residual_upper", cases)
    write_rows(out / "conservation-holdout-differences.csv",
               "cohort family section split banks rule meters target local full label changed_pressure cap "
               "true_residual residual_lower residual_upper", disagreements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.archive, args.output)
