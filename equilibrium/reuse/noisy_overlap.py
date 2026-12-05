"""Bound calibration ambiguity when overlapping metadata are recorded separately."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from commission_information import placement_value
from fixed_total_regret import matching_bounds
from overlap_regret import sections, worst_regret
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, PRIMARY, LocalScore, flow, write_rows
from sparse_regret_selection import KINDS, SHIFT, archived_labels, load_intervals
from spe10_commission import M, TEST, TRAIN, choose, table
from spe10_commission_ablation import grade


ERRORS = (0, 0.001, 0.0025, 0.01)
PROFILES = ("offset", "alternating", "uniform")
REPRESENTATIONS = ("raw", "coarse")


def codes(values):
    scaled = values.copy()
    scaled[:, 0] = 16 * np.log2(values[:, 0])
    scaled[:, 1:] *= 4 * M
    return np.floor(scaled).astype(int)


def edges_from_intervals(left, right):
    a, b = left
    c, d = right
    return np.all((a[:, None, :] <= d[None, :, :]) & (c[None, :, :] <= b[:, None, :]), axis=2)


def intervals(smallest, largest, error, coarse):
    if coarse:
        low_code = codes(smallest)
        high_code = codes(largest) + 1
        smallest = low_code / (4 * M)
        largest = high_code / (4 * M)
        smallest[:, 0] = np.exp2(low_code[:, 0] / 16)
        largest[:, 0] = np.exp2(high_code[:, 0] / 16)
    # Enlarge the inverted interval slightly to cover roundoff at exact contact.
    return smallest / (1 + error) - 1e-12, largest / (1 - error) + 1e-12


def graph(left, right, left_error, right_error, coarse, uniform):
    if not left_error:
        a, b = (codes(left), codes(right)) if coarse else (left, right)
        return np.all(a[:, None, :] == b[None, :, :], axis=2)
    if uniform:
        a = intervals(left * (1 - left_error), left * (1 + left_error), left_error, coarse)
        b = intervals(right * (1 - right_error), right * (1 + right_error), right_error, coarse)
    else:
        a = intervals(left, left, left_error, coarse)
        b = intervals(right, right, right_error, coarse)
    return edges_from_intervals(a, b)


def verify_matchings():
    rng = np.random.default_rng(20261205)
    for n in range(2, 7):
        for _ in range(5):
            edges = np.eye(n, dtype=bool) | (rng.random((n, n)) < 0.38)
            passes = rng.random((n, n)) < 0.54
            counts = [
                int(passes[np.arange(n), pair].sum())
                for pair in permutations(range(n))
                if edges[np.arange(n), pair].all()
            ]
            assert matching_bounds(passes, edges) == [min(counts), max(counts)]


def crossing(scores, i, expected, archived):
    n = len(scores)
    left_energy = [s.block(i - 2, DOUBLE)[0][1] for s in scores]
    right_energy = np.array([s.block(i, DOUBLE)[0][1] for s in scores])
    threshold = np.array([s.pass_energy for s in scores])
    aligned = np.array(left_energy)[:, None] + right_energy < threshold
    assert int(aligned.trace()) == expected
    passes = aligned[:, ::-1]
    actual_pairs = np.arange(n), np.arange(n - 1, -1, -1)
    alternating = (-1) ** (np.arange(n)[:, None] + np.arange(3)[None, :])
    found = {}
    for error in ERRORS:
        right_error = np.array([0., error, error])
        for j, profile in enumerate(PROFILES):
            uniform = profile == "uniform"
            sign = 0 if uniform else (1 if profile == "offset" else alternating)
            left = archived * (1 + sign * error)
            right = (archived * (1 - sign * right_error))[::-1]
            bounds = {}
            equality_failed = equality_missed = ""
            if not uniform:
                left_codes, right_codes = codes(left), codes(right)
                equality_failed = int(Counter(map(tuple, left_codes)) != Counter(map(tuple, right_codes)))
                if not equality_failed:
                    equal = (left_codes[:, None, :] == right_codes[None, :, :]).all(axis=2)
                    low, high = matching_bounds(passes, equal)
                    equality_missed = int(not low <= expected <= high)
            for rep in REPRESENTATIONS:
                allowed = graph(left, right, error, right_error, rep == "coarse", uniform)
                assert allowed[actual_pairs].all()
                lo, hi = matching_bounds(passes, allowed)
                assert lo <= expected <= hi
                bounds[rep] = (allowed, lo, hi)
            assert np.all(~bounds["raw"][0] | bounds["coarse"][0])
            if uniform:
                for earlier in PROFILES[:j]:
                    for rep in REPRESENTATIONS:
                        assert np.all(~found[error, earlier, rep][0] | bounds[rep][0])
            for rep, (allowed, lo, hi) in bounds.items():
                found[error, profile, rep] = (allowed, lo, hi, equality_failed, equality_missed)
    return found


def lock(archive, out):
    verify_matchings()
    synchronous = load_intervals()
    layouts, details, summary = [], [], []
    n = len(TRAIN)
    for cohort, family, section, make_net in sections(archive):
        key = cohort, family, section
        scores, ratios = [], []
        for outlet in TRAIN:
            net = make_net(outlet)
            p, q = flow(net)
            ratios.append(p / net[-1])
            scores.append(LocalScore(q, ratios[-1], PRIMARY))
        shares = np.array([s.shares for s in scores])
        known = sum(table(s, range(M-1), include_four=False) for s in scores)
        full = sum(table(s, range(M-1)) for s in scores)
        bounds = {}
        for i in range(2, M-1):
            expected = full[i, DOUBLE, DOUBLE] - known[i, DOUBLE, DOUBLE]
            metadata = np.column_stack((ratios, shares[:, i-1:i+1]))
            for scenario, (allowed, lo, hi, failed, missed) in crossing(scores, i, expected, metadata).items():
                error, profile, rep = scenario
                if error == 0 and rep == "coarse":
                    assert (lo, hi) == synchronous[(*key, "overlap-codes")][i]
                low, high = bounds.setdefault(scenario, (known.copy(), known.copy()))
                low[i, DOUBLE, DOUBLE] += lo
                high[i, DOUBLE, DOUBLE] += hi
                details.append((*key, i, *scenario, int(allowed.sum()), lo, hi, expected, failed, missed))

        low, high = bounds[0, "offset", "coarse"]
        ideal = choose(low + high, 2 * n, KINDS)
        oracle = choose(full, n, KINDS)
        assert ideal == oracle
        lower = known.copy()
        for i, (lo, _) in synchronous[(*key, "unconditional")].items():
            lower[i, DOUBLE, DOUBLE] += lo
        proposals = {"shared-coarse": ideal, "unconditional": choose(lower, n, KINDS)}
        optimum = placement_value(full, oracle, n)
        for scenario, (low, high) in bounds.items():
            error, profile, rep = scenario
            layout = ideal if profile == "uniform" else choose(low + high, 2 * n, KINDS)
            if error == PRIMARY and profile != "uniform":
                proposals[f"{profile}-{rep}"] = layout
            bound = worst_regret(low, high, layout, n)
            regret = (optimum - placement_value(full, layout, n)) / (2 * n)
            assert 0 <= regret <= bound
            summary.append((*key, *scenario, int((high - low).sum()), regret, bound, int(layout == oracle)))
        layouts.append((*key, proposals))

    (out / "noisy-overlap-lock.json").write_text(json.dumps(layouts, separators=(",", ":")) + "\n")
    write_rows(out / "noisy-overlap-crossings.csv",
               "cohort family section boundary error profile representation edges pass_lower pass_upper "
               "pass_actual equal_code_infeasible equal_code_misses_actual", details)
    write_rows(out / "noisy-overlap-calibration.csv",
               "cohort family section error profile representation summed_width actual_regret "
               "regret_bound matches_full_calibration", summary)


def four_bank_labels():
    reference = defaultdict(dict)
    with (ROOT / "sparse-regret-selection-shift-pressure.csv").open() as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ("cohort", "family", "section", "banks"))
            p_head, p_flow, cap = (float(row[k]) for k in ("pressure_head", "pressure_flow", "cap"))
            label = int(row["label"])
            assert max(p_head, p_flow) <= cap if label == 1 else min(p_head, p_flow) > cap
            reference[key][int(row["target"])] = label, p_head, cap
    return reference


def evaluate(archive, out):
    locked = json.loads((out / "noisy-overlap-lock.json").read_text())
    references = {"three-bank": archived_labels(), "four-bank": four_bank_labels()}
    rows, totals = [], defaultdict(lambda: np.zeros(2, dtype=int))
    for record, (cohort, family, section, make_net) in zip(locked, sections(archive), strict=True):
        key = cohort, family, section
        assert list(key) == record[:3]
        layouts = {rule: tuple(map(tuple, groups)) for rule, groups in record[3].items()}
        for stage, schedule in (("three-bank", TEST), ("four-bank", SHIFT)):
            for banks in schedule:
                bank = "-".join(map(str, banks))
                net = make_net(banks)
                p, q = flow(net)
                r = net[-1]
                labels, truth, cap = map(np.array, zip(*(references[stage][(*key, bank)][j] for j in range(M-1))))
                np.testing.assert_allclose(p + 2 * r / M**2, cap, rtol=2e-8)
                assert np.array_equal(labels, np.where(truth <= cap, 1, -1))
                achieved = {groups: grade(groups, p, q, labels, r) for groups in sorted(set(layouts.values()))}
                for rule, groups in layouts.items():
                    guaranteed, witnessed = achieved[groups]
                    lower = 2 * len(groups) + 3 * (M - 1 - witnessed)
                    upper = 2 * len(groups) + 3 * (M - 1 - guaranteed)
                    assert lower <= upper
                    totals[family, stage, rule] += [lower, upper]
                    rows.append((*key, stage, bank, rule, lower/2, upper/2))
    write_rows(out / "noisy-overlap-holdout.csv",
               "cohort family section holdout banks rule online_lower online_upper", rows)
    write_rows(out / "noisy-overlap-cost.csv", "family holdout rule online_lower online_upper",
               [(*key, low/2, high/2) for key, (low, high) in totals.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "grade"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    (lock if args.mode == "lock" else evaluate)(args.archive, args.output)
