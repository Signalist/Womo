"""Intersect local marginal certificates with a known integer total."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from math import ceil, floor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import coo_matrix

from commission_information import placement_value
from overlap_regret import sections, worst_regret
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from spe10_commission import M, TRAIN, choose, table


class PathMarginals:
    """A DAG flow with fixed consecutive triple masses in each public category."""

    def __init__(self, records, counts, tags, total=None):
        groups = defaultdict(list)
        for tag, record, freq in zip(tags, records, counts, strict=True):
            groups[int(tag)].append((tuple(map(int, record)), int(freq)))
        length = len(records[0])
        row_ids, rhs, entries, scores = {}, [], [], []

        def row(key, value=0):
            if key not in row_ids:
                row_ids[key] = len(rhs)
                rhs.append(value)
            return row_ids[key]

        for tag, records in sorted(groups.items()):
            triples = [Counter() for _ in range(length-2)]
            for values, count in records:
                for i, masses in enumerate(triples):
                    masses[values[i:i+3]] += count
            remaining_low = np.zeros(length+1, dtype=int)
            remaining_high = remaining_low.copy()
            for i in range(length-1, -1, -1):
                remaining_low[i] = remaining_low[i+1] + min(v[i] for v, _ in records)
                remaining_high[i] = remaining_high[i+1] + max(v[i] for v, _ in records)

            def possible(mass, depth):
                return total is None or (
                    mass + remaining_low[depth] <= total[1] and mass + remaining_high[depth] >= total[0]
                )

            def add(depth, previous, key, triple, window):
                col = len(scores)
                scores.append((tag, depth-2, window))
                entries.append((row((tag, depth, triple, "marginal"), triples[depth-3][triple]), col, 1))
                if previous is not None:
                    entries.append((row((tag, depth-1, previous, "flow")), col, -1))
                if depth < length:
                    entries.append((row((tag, depth, key, "flow")), col, 1))

            layer = set()
            for triple in sorted(triples[0]):
                mass = sum(triple) if total is not None else 0
                if possible(mass, 3):
                    key = triple, mass
                    layer.add(key)
                    add(3, None, key, triple, ())
            for depth in range(4, length+1):
                successors = defaultdict(list)
                for triple in sorted(triples[depth-3]):
                    successors[triple[:2]].append(triple)
                current = set()
                for previous in sorted(layer):
                    prev_triple, previous_mass = previous
                    for triple in successors[prev_triple[1:]]:
                        mass = previous_mass + triple[-1] if total is not None else 0
                        if possible(mass, depth):
                            key = triple, mass
                            current.add(key)
                            add(depth, previous, key, triple, (*prev_triple, triple[-1]))
                layer = current
            # Keep every prescribed marginal, even if the support has removed all of its arcs.
            for i, masses in enumerate(triples):
                for triple, freq in masses.items():
                    row((tag, i+3, triple, "marginal"), freq)
        rows, columns, values = zip(*entries, strict=True)
        self.a = coo_matrix((values, (rows, columns)), shape=(len(rhs), len(scores))).tocsc()
        self.b = np.array(rhs)
        self.scores = scores

    def maximum(self, values):
        objective = -np.asarray(values, dtype=float)
        result = linprog(objective, A_eq=self.a, b_eq=self.b, bounds=(0, None), method="highs")
        assert result.success and np.max(np.abs(self.a @ result.x - self.b)) < 1e-8
        return -result.fun


def check_enumeration(out):
    rows = []
    for size in (6, 7):
        states = np.array(list(product((0, 1), repeat=size)))
        source = states[states.sum(axis=1) == 3]
        if size == 6:
            frequencies = np.ones(len(source), dtype=int)
            signs = tuple(product((-1, 0, 1), repeat=3))
        else:
            frequencies = np.random.default_rng(20261205).integers(1, 5, len(source))
            signs = ((1, -1, 1, -1), (-1, 1, 0, 1), (1, 1, 1, 1))
        alphabet = tuple(product((0, 1), repeat=3))
        rhs = np.array([
            np.all(source[:, i:i+3] == word, axis=1) @ frequencies
            for i in range(size-2) for word in alphabet
        ])
        counts = np.array([
            np.all(states[:, i:i+3] == word, axis=1)
            for i in range(size-2) for word in alphabet
        ])
        thresholds = (3, 4, 4, 5)
        score = [(states[:, i:i+4] @ [1, 2, 3, 1]) < thresholds[i] for i in range(size-3)]
        for total in (None, (3, 3)):
            graph = PathMarginals(source, frequencies, np.zeros(len(source), dtype=int), total)
            support = np.ones(len(states), dtype=bool) if total is None else states.sum(axis=1) == 3
            for signed in signs:
                obj = -(np.array(signed) @ score)
                exact = linprog(obj[support], A_eq=counts[:, support], b_eq=rhs, bounds=(0, None), method="highs")
                path = graph.maximum([
                    (int(np.dot(window, [1, 2, 3, 1]) < thresholds[i-2]) * signed[i-2]) if window else 0
                    for _, i, window in graph.scores
                ])
                assert exact.success and abs(-exact.fun - path) < 1e-8
                if size == 6 and signed == (1, -1, 1):
                    assert abs(path - (13 if total is None else 7)) < 1e-8
                rows.append((size, "none" if total is None else 3, "|".join(map(str, signed)),
                             path / sum(frequencies), -exact.fun / sum(frequencies), len(graph.scores)))
    write_rows(out / "fixed-total-regret-enumeration.csv",
               "channels total signs path_value enumeration_value arcs", rows)


def crossing_masks(graph, resolution):
    """Certain and possible pass predicates for each four-port interval."""
    certain = defaultdict(lambda: np.zeros(len(graph.scores), dtype=bool))
    possible = defaultdict(lambda: np.zeros(len(graph.scores), dtype=bool))
    t = (1 + PRIMARY) / (1 - PRIMARY)
    for edge, (tag, i, window) in enumerate(graph.scores):
        if not window:
            continue
        left = sum(window[:2])
        right = sum(window[2:])
        high_h = 2 / M**2 - 2e-9 * 2 ** (tag / 16)
        low_h = 2 / M**2 - 2e-9 * 2 ** ((tag+1) / 16)
        e_low = min(1, t * left / resolution)**2 + min(1, t * right / resolution)**2
        e_high = min(1, t * (left+2) / resolution)**2 + min(1, t * (right+2) / resolution)**2
        certain[i][edge] = e_high < low_h - 1e-12
        possible[i][edge] = e_low < high_h + 1e-12
    return certain, possible


def original_bounds():
    with (ROOT / "overlap-regret-layouts.csv").open() as f:
        open_sections = {
            (r["cohort"], r["family"], r["section"]): r for r in csv.DictReader(f)
            if r["tag"] == "overlap-codes" and float(r["regret_bound"]) > 0
        }
    with (ROOT / "overlap-regret-crossings.csv").open() as f:
        bounds = defaultdict(dict)
        for r in csv.DictReader(f):
            key = r["cohort"], r["family"], r["section"]
            if key in open_sections and r["tag"] == "overlap-codes":
                bounds[key][int(r["boundary"])] = tuple(int(r[k]) for k in ("pass_lower", "pass_upper", "pass_actual"))
    return open_sections, bounds


def run(archive, out):
    open_sections, previous = original_bounds()
    crossing_rows, compare_rows = [], []
    count = len(TRAIN)
    for cohort, family, name, make_net in sections(archive):
        key = cohort, family, name
        if key not in open_sections:
            continue
        q, p = [], []
        for banks in TRAIN:
            net = make_net(banks)
            pressure, shares = flow(net)
            q.append(shares)
            p.append(pressure / net[-1])
        shares = np.array(q)
        assert np.min(shares) >= 0
        tags = np.floor(16 * np.log2(p)).astype(int)
        scores = [LocalScore(x, ratio, PRIMARY) for x, ratio in zip(shares, p, strict=True)]
        base = sum(table(s, range(M-1), include_four=False) for s in scores)
        full = sum(table(s, range(M-1)) for s in scores)
        candidate = tuple(tuple(map(int, g.split(","))) for g in open_sections[key]["layout"].split("|") if g)
        oracle = choose(full, count, (SINGLE, DOUBLE))
        actual = (placement_value(full, oracle, count) - placement_value(full, candidate, count)) / (2*count)
        assert actual == float(open_sections[key]["actual_regret"])
        old_regret = float(open_sections[key]["regret_bound"])
        for resolution in (96, 384):
            codes = np.floor(resolution * shares / shares.sum(axis=1)[:, None]).astype(int)
            total = resolution - M + 1, resolution
            assert np.all((total[0] <= codes.sum(axis=1)) & (codes.sum(axis=1) <= total[1]))
            earlier = {i: (low, high) for i, (low, high, _) in previous[key].items()}
            bound = old_regret
            for label, allowed in (("triple-codes", None), ("known-total", total)):
                graph = PathMarginals(codes, np.ones(count, dtype=int), tags, allowed)
                certain, possible = crossing_masks(graph, resolution)
                low, high = base.copy(), base.copy()
                interval_width = 0
                for i, (lo, hi, actual_count) in previous[key].items():
                    if lo != hi:
                        lp_low = -graph.maximum(-certain[i].astype(int))
                        lp_high = graph.maximum(possible[i])
                        before_lo, before_hi = earlier[i]
                        # The replay is an unweighted archive, so an actual pass count is integral.
                        lo = max(before_lo, ceil(lp_low - 1e-7))
                        hi = min(before_hi, floor(lp_high + 1e-7))
                        crossing_rows.append((*key, resolution, label, i, lo, hi, actual_count, lp_low, lp_high))
                    assert lo <= actual_count <= hi
                    low[i, DOUBLE, DOUBLE] += lo
                    high[i, DOUBLE, DOUBLE] += hi
                    earlier[i] = lo, hi
                    interval_width += hi-lo
                new_bound = worst_regret(low, high, candidate, count)
                assert 0 <= actual <= new_bound <= bound
                bound = new_bound
                compare_rows.append((*key, resolution, label, graph.a.shape[1], graph.a.shape[0],
                                     interval_width, actual, bound, old_regret))
    assert len(compare_rows) == 4 * len(open_sections)
    write_rows(out / "fixed-total-regret-layouts.csv",
               "cohort family section bins method arcs constraints interval_width actual_regret regret_bound old_bound",
               compare_rows)
    write_rows(out / "fixed-total-regret-crossings.csv",
               "cohort family section bins method boundary pass_lower pass_upper pass_actual path_lower path_upper",
               crossing_rows)


def subtotal_bounds(records):
    """Optimize both ends of an interval over contiguous short partitions."""
    low = [0.0]
    high = [0.0]
    for end in range(1, records.shape[1]+1):
        options = []
        for width in range(1, min(3, end)+1):
            start = end - width
            totals = records[:, start:end].sum(axis=1)
            options.append((low[start] + totals.min(), high[start] + totals.max()))
        low.append(max(x for x, _ in options))
        high.append(min(y for _, y in options))
    return low[-1], high[-1]


def matching_bounds(passes, allowed):
    limits = []
    for cost in (passes, ~passes):
        rows, cols = linear_sum_assignment(np.where(allowed, cost, np.inf))
        assert len(rows) == len(passes) and allowed[rows, cols].all()
        limits.append(int(passes[rows, cols].sum()))
    return limits


def continuous(archive, out):
    eligible, previous = original_bounds()
    crossing_rows, compare_rows = [], []
    count = len(TRAIN)
    for cohort, family, name, make_net in sections(archive):
        key = cohort, family, name
        if key not in eligible:
            continue
        scores, ratios = [], []
        for banks in TRAIN:
            net = make_net(banks)
            p, q = flow(net)
            ratios.append(p / net[-1])
            scores.append(LocalScore(q, ratios[-1], PRIMARY))
        records = np.array([s.shares for s in scores])
        pressure_codes = np.floor(16 * np.log2(ratios)).astype(int)
        flow_codes = np.floor(4 * M * records).astype(int)
        base = sum(table(s, range(M-1), include_four=False) for s in scores)
        low, high = base.copy(), base.copy()
        for i, (baseline_lo, baseline_hi, actual_count) in previous[key].items():
            lo, hi = baseline_lo, baseline_hi
            if lo != hi:
                pressure_bounds = {}
                for tag in np.unique(pressure_codes):
                    tagged = records[pressure_codes == tag]
                    before = subtotal_bounds(tagged[:, :i-2])
                    after = subtotal_bounds(tagged[:, i+2:])
                    pressure_bounds[tag] = before[0] + after[0], before[1] + after[1]
                left_mass = records[:, i-2:i].sum(axis=1)
                right_mass = records[:, i:i+2].sum(axis=1)
                left_e = np.array([s.block(i-2, DOUBLE)[0][1] for s in scores])
                right_e = np.array([s.block(i, DOUBLE)[0][1] for s in scores])
                threshold = np.array([s.pass_energy for s in scores])
                memberships = defaultdict(list)
                for j, codes in enumerate(zip(pressure_codes, flow_codes[:, i-1], flow_codes[:, i], strict=True)):
                    memberships[codes].append(j)
                lo = hi = base_min = base_max = removed = edges = 0
                for (tag, _, _), indices in memberships.items():
                    passes = left_e[indices, None] + right_e[indices] < threshold[indices]
                    outside = 1 - left_mass[indices, None] - right_mass[indices]
                    minimum, maximum = pressure_bounds[tag]
                    allowed = (minimum - 2e-9 <= outside) & (outside <= maximum + 2e-9)
                    assert np.diag(allowed).all()
                    a, b = matching_bounds(passes, np.ones_like(allowed))
                    x, y = matching_bounds(passes, allowed)
                    base_min += a
                    base_max += b
                    lo += x
                    hi += y
                    edges += allowed.size
                    removed += np.count_nonzero(~allowed)
                assert (base_min, base_max) == (baseline_lo, baseline_hi)
                crossing_rows.append((*key, i, baseline_lo, baseline_hi, lo, hi, actual_count, edges, removed))
            assert baseline_lo <= lo <= actual_count <= hi <= baseline_hi
            low[i, DOUBLE, DOUBLE] += lo
            high[i, DOUBLE, DOUBLE] += hi
        old = eligible[key]
        candidate = tuple(tuple(map(int, g.split(","))) for g in old["layout"].split("|") if g)
        actual = float(old["actual_regret"])
        certified = worst_regret(low, high, candidate, count)
        assert 0 <= actual <= certified <= float(old["regret_bound"])
        compare_rows.append((*key, actual, float(old["regret_bound"]), certified))
    assert len(compare_rows) == len(eligible)
    write_rows(out / "continuous-total-pairing-crossings.csv",
               "cohort family section boundary old_lower old_upper pass_lower pass_upper pass_actual edges removed",
               crossing_rows)
    write_rows(out / "continuous-total-pairing-regret.csv",
               "cohort family section actual_regret old_regret_bound new_regret_bound", compare_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    if args.continuous:
        continuous(args.archive, args.output)
    else:
        check_enumeration(args.output)
        run(args.archive, args.output)
