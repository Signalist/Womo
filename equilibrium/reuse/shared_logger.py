"""Certify a pressure layout from two logger streams sharing one permutation."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

from cap_averaging import M, TRAIN, calibration, panels, pressure_cuts
from commission_information import placement_value
from paired_record_queries import CAPS, ERROR, N, SCALAR_TOLERANCE, crossing_positions, plan, reference_costs
from precision_placement import reference_panel
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, flow, write_rows
from sparse_regret_selection import enumerate_layouts, signature_optima


CROSSINGS = tuple(range(2, M - 1))
FIRST = (0, 1)
SERVICE = tuple(sorted(
    combinations(range(8), 5),
    key=lambda b: sha256(("shared-logger-service-20261205:"+"".join(map(str,b))).encode()).hexdigest()
)[:16])
POLICIES = ("joint-targeted", "joint-fixed", "box-targeted")


def assignment(cost, support, maximize=False):
    """Use exact integer costs with an explicit feasibility mask."""
    rows, cols = linear_sum_assignment(np.where(support, -cost if maximize else cost, np.inf))
    assert np.array_equal(rows, np.arange(len(support))) and np.all(support[rows, cols])
    return int(cost[rows, cols].sum()), cols


def feasible_edges(support):
    """Edges on alternating cycles relative to one feasible perfect matching."""
    _, partner = assignment(np.zeros_like(support, dtype=int), support)
    aligned = support[:, partner]
    _, component = connected_components(aligned, directed=True, connection="strong")
    keep = np.zeros_like(support)
    keep[:, partner] = aligned & (component[:, None] == component[None, :])
    return keep


class PartialJoin:
    def __init__(self, mask, features, base, flow_keys, boundaries=CROSSINGS):
        self.allowed = mask
        self.features = features
        self.base = base
        self.boundaries = boundaries
        n = len(mask)
        self.n = n
        self.keys = flow_keys
        self.rows = np.arange(n)
        self.cols = np.arange(n)
        self.confirmed = np.zeros(len(features), dtype=int)
        self.restrict()

    def restrict(self):
        ix = np.ix_(self.rows, self.cols)
        self.edges = feasible_edges(self.allowed[ix])
        self.costs = self.features[:, self.rows, :][:, :, self.cols]

    def commit(self, i, j):
        assert self.allowed[i, j] and self.edges[
            np.searchsorted(self.rows, i), np.searchsorted(self.cols, j)
        ]
        self.confirmed += self.features[:, i, j]
        self.rows = self.rows[self.rows != i]
        self.cols = self.cols[self.cols != j]
        self.restrict()

    def terms(self, count):
        result = self.base.copy()
        result[list(self.boundaries), DOUBLE, DOUBLE] += count
        return result

    def intervals(self):
        lower, upper = [], []
        size = len(self.rows)
        for values, locked in zip(self.costs, self.confirmed, strict=True):
            present = values[self.edges]
            if np.all(present == present[0]):
                lo = hi = size * int(present[0])
            else:
                lo, _ = assignment(values, self.edges)
                hi, _ = assignment(values, self.edges, maximize=True)
            lower.append(locked + lo)
            upper.append(locked + hi)
        return self.terms(lower), self.terms(upper)

    def sorted_terms(self):
        a, b = self.keys
        ii = np.argsort(a[self.rows], kind="stable")
        jj = np.argsort(b[self.cols], kind="stable")
        assert np.all(self.edges[ii, jj])
        return self.terms(self.confirmed + self.costs[:, ii, jj].sum(axis=1))

    def signed(self, first, second):
        add, subtract = crossing_positions(first), crossing_positions(second)
        return np.array([int(i in add) - int(i in subtract) for i in self.boundaries])

    def comparison(self, contender, incumbent):
        signed = self.signed(contender, incumbent)
        values = np.tensordot(signed, self.costs, axes=1)
        maximum, _ = assignment(values, self.edges, maximize=True)
        known = placement_value(self.base, contender, self.n) - placement_value(
            self.base, incumbent, self.n
        )
        return int(known + 3 * (signed @ self.confirmed + maximum))

    def regret(self, incumbent, low, high, joint, budget=8):
        optimistic = high.copy()
        occupied = crossing_positions(incumbent)
        for i in occupied:
            optimistic[i, DOUBLE, DOUBLE] = low[i, DOUBLE, DOUBLE]
        lower_value = placement_value(low, incumbent, self.n)
        if not joint:
            candidate = signature_optima(optimistic, self.n, (), budget)[0][-1]
            return max(0, int(placement_value(optimistic, candidate, self.n) - lower_value)), candidate, 0

        positions = tuple(np.flatnonzero((high - low)[:, DOUBLE, DOUBLE]))
        options = signature_optima(low, self.n, positions, budget)
        ceiling = []
        for mask, (inverse_value, _, _, candidate) in options.items():
            extras = sum(
                high[i, DOUBLE, DOUBLE] - low[i, DOUBLE, DOUBLE]
                for j, i in enumerate(positions)
                if i not in occupied and mask & (1 << j)
            )
            ceiling.append((int(-inverse_value - lower_value + 3 * extras), candidate))
        value, contender, calls = 0, incumbent, 0
        for bound, candidate in sorted(ceiling, key=lambda item: (-item[0], item[1])):
            if bound <= value:
                break
            current = self.comparison(candidate, incumbent)
            assert current <= bound
            calls += 1
            if current > value:
                value, contender = current, candidate
        return value, contender, calls

    def next_row(self, contender, incumbent, fixed):
        active = np.flatnonzero(self.edges.sum(axis=1) > 1)
        assert len(active)
        if fixed:
            return int(self.rows[active[0]])
        signed = self.signed(contender, incumbent)
        matrix = np.tensordot(signed, self.costs, axes=1)
        best = min(active, key=lambda i: (
            -int(np.ptp(matrix[i, self.edges[i]])), self.rows[i]
        ))
        return int(self.rows[best])


def audit(output):
    result = []
    rng = np.random.default_rng(20261205)
    n, size, budget = 5, 8, 3
    boundaries = tuple(range(2, size - 1))
    layouts = enumerate_layouts(size, budget)
    for fixture in range(16):
        flow_a, flow_b = np.sort(rng.normal(size=n)), np.sort(rng.normal(size=n))
        delta = max(abs(flow_a - flow_b)) + (0.1 if fixture % 2 else 0.)
        edges = np.abs(flow_a[:, None] - flow_b[None, :]) <= delta + 1e-12
        base = rng.integers(0, 3, (size, 3, 3))
        features = rng.integers(0, 2, (len(boundaries), n, n))
        state = PartialJoin(edges, features, base, (flow_a, flow_b), boundaries)
        feasible = [p for p in permutations(range(n)) if np.all(edges[np.arange(n), p])]
        brute_edges = np.zeros_like(edges)
        for p in feasible:
            brute_edges[np.arange(n), p] = True
        np.testing.assert_array_equal(state.edges, brute_edges)
        values = np.array([
            [placement_value(state.terms(features[:, np.arange(n), p].sum(axis=1)), layout, n)
             for layout in layouts]
            for p in feasible
        ])
        expected = (values.max(axis=1)[:, None] - values).max(axis=0)
        low, high = state.intervals()
        mismatches = 0
        for layout, want in zip(layouts, expected, strict=True):
            exact, _, _ = state.regret(layout, low, high, joint=True, budget=budget)
            conservative, _, _ = state.regret(layout, low, high, joint=False, budget=budget)
            assert exact == want <= conservative
            mismatches += conservative > exact
        result.append((fixture, len(feasible), len(layouts), mismatches, int(edges.sum()), int(brute_edges.sum())))
    write_rows(output / "shared-logger-audit.csv",
               "fixture permutations layouts strictly_smaller_joint raw_edges possible_edges", result)


def color(index):
    return int(index % 4 not in FIRST)


def logger_records(key, q, ratio, error, gate):
    full, low, _, detail = calibration(q, ratio, ERROR, CAPS)
    base = np.rint(N * low).astype(int)
    for i, lo, *_ in detail:
        base[i, DOUBLE, DOUBLE] -= round(N * lo)
    measured = q[:, :-1] + q[:, 1:]
    # The evaluator knows the error pattern. Both loggers release only their readings.
    ri, ci = np.indices(measured.shape)
    measured *= 1 + error * (1 - 2 * ((ri + ci // 2 + ci % 2) % 2))
    # The even starts form a disjoint cover, split equally between the two loggers.
    totals = tuple(measured[:, [j for j in range(0, M - 1, 2) if color(j) == c]].sum(axis=1)
                   for c in (0, 1))
    orders = tuple(np.array(sorted(range(N), key=lambda k: sha256(
        "|".join(map(str, ("shared-logger-20261205", *key, c, k))).encode()
    ).hexdigest())) for c in (0, 1))
    a, b = totals[0][orders[0]], 1 - totals[1][orders[1]]
    mask = np.abs(a[:, None] - b[None, :]) <= error + 2e-12 if gate else np.ones((N, N), dtype=bool)
    join = np.argsort(orders[1])[orders[0]]
    assert np.all(mask[np.arange(N), join])
    factor = (1 + ERROR) / ((1 - ERROR) * (1 - error))
    upper = M**2 * np.minimum(1., factor * measured)**2
    _, guard = pressure_cuts(np.zeros(N), np.zeros(N), ratio)
    features = []
    for i in CROSSINGS:
        first, second = (i-2, i) if color(i-2) == 0 else (i, i-2)
        value_a = upper[orders[0], first] + guard[orders[0]]
        value_b = upper[orders[1], second]
        features.append(value_a[:, None] + value_b[None, :] < CAPS[0])
    features = np.array(features, dtype=np.int8)
    evaluator = PartialJoin(mask, features, base, (a, b))
    aligned = evaluator.terms(features[:, np.arange(N), join].sum(axis=1))
    if error == 0:
        np.testing.assert_array_equal(aligned, np.rint(N * full).astype(int))
    return mask, features, base, (a, b), aligned, join


def full_join_queries(public, hidden):
    state = PartialJoin(*public)
    total = 0
    while np.any(state.edges.sum(axis=1) > 1):
        i = state.next_row((), (), fixed=True)
        state.commit(i, hidden[i])
        total += 1
    return total


def layout_string(layout):
    return "|".join("-".join(map(str, g)) for g in layout)


def try_policy(public, aligned, hidden, key, rule, trace):
    state = PartialJoin(*public)
    best = placement_value(aligned, plan(aligned), N)
    recorded = {}
    purchases = 0
    while len(recorded) < 2:
        lo, hi = state.intervals()
        incumbent = plan(state.sorted_terms())
        value, contender, assignments = state.regret(incumbent, lo, hi, joint=(rule != "box-targeted"))
        realized = int(best - placement_value(aligned, incumbent, N))
        assert 0 <= realized <= value
        for label, tolerance in (("tolerance", SCALAR_TOLERANCE), ("exact", 0)):
            if label not in recorded and value <= tolerance:
                recorded[label] = purchases, incumbent, value, realized
        if len(recorded) == 2:
            break
        i = state.next_row(contender, incumbent, fixed=(rule == "joint-fixed"))
        j = hidden[i]
        purchases += 1
        trace.append((*key, rule, purchases, i, j, value, realized, assignments,
                      layout_string(incumbent), layout_string(contender)))
        state.commit(i, j)
    return recorded


def lock(archive, out):
    audit(out)
    diagnostics, results, trace, locked = [], [], [], []
    for cohort, family, section, make_net in panels(archive):
        key = cohort, family, section
        p, q = map(np.array, zip(*(flow(make_net(banks)) for banks in TRAIN), strict=True))
        ratio = p / make_net(TRAIN[0])[-1]
        # Remove numerical residual in the unit-flow solve before emulating the logs.
        q /= q.sum(axis=1, keepdims=True)
        for label, error, gated in (
            ("clean-gate", 0., True), ("noisy-wide", ERROR, False), ("noisy-gate", ERROR, True)
        ):
            *public, aligned, join = logger_records(key, q, ratio, error, gated)
            state = PartialJoin(*public)
            mean = plan(state.sorted_terms())
            lo, hi = state.intervals()
            midpoint = plan(lo + hi, 2 * N)
            box, _, _ = state.regret(mean, lo, hi, joint=False)
            joint, _, assignments = state.regret(mean, lo, hi, joint=True)
            best_layout = plan(aligned)
            best_val = placement_value(aligned, best_layout, N)
            observed = best_val - placement_value(aligned, mean, N)
            assert 0 <= observed <= joint <= box
            assert np.all(state.edges[np.arange(N), join])
            diagnostics.append((*key, label, int(np.sum(public[0])), int(np.sum(state.edges)),
                                int(np.sum(state.edges.sum(axis=1) == 1)), int(np.sum(hi - lo)),
                                box, joint, int(observed), assignments, int(mean == best_layout)))
            if label != "noisy-gate":
                continue
            chosen = {}
            for name, layout, cost in (
                ("sort-no-link", mean, 0), ("midpoint-no-link", midpoint, 0),
                ("full-join", best_layout, full_join_queries(public, join))
            ):
                bx, _, _ = state.regret(layout, lo, hi, joint=False)
                jr, _, _ = state.regret(layout, lo, hi, joint=True)
                actual = best_val - placement_value(aligned, layout, N)
                assert 0 <= actual <= jr <= bx
                report_bound = 0 if name == "full-join" else jr
                chosen[name] = (cost, layout)
                results.append((*key, name, cost, report_bound, int(actual), layout_string(layout)))
            for rule in POLICIES:
                for stop, (cost, layout, bound, actual) in try_policy(public, aligned, join, key, rule, trace).items():
                    name = f"{rule}:{stop}"
                    chosen[name] = (cost, layout)
                    results.append((*key, name, cost, bound, actual, layout_string(layout)))
            locked.append((*key, chosen))
    (out / "shared-logger-lock.json").write_text(json.dumps(locked, separators=(",", ":")) + "\n")
    write_rows(out / "shared-logger-diagnostic.csv",
               "cohort family section interface candidate_edges feasible_edges inferred_links width_sum "
               "box_regret joint_regret actual_regret signed_assignments same_as_full", diagnostics)
    write_rows(out / "shared-logger-calibration.csv",
               "cohort family section rule queries bound actual_regret layout", results)
    write_rows(out / "shared-logger-trace.csv",
               "cohort family section rule query row partner bound_before actual_before signed_assignments "
               "incumbent contender", trace)


def grade(archive, out):
    locks = json.loads((out / "shared-logger-lock.json").read_text())
    costs, pressure = [], []
    groups = defaultdict(lambda: np.zeros(3))
    for source, saved in zip(panels(archive), locks, strict=True):
        cohort, family, section, make_net = source
        assert [cohort, family, section] == saved[:3]
        key = (cohort, family, section)
        p, q, r, refs, _, _ = reference_panel(make_net, SERVICE)
        truth = (refs - p[:, None, None]) * M**2 / r[:, None, None]
        assert np.array_equal(truth[:, :, 0] < CAPS[0], truth[:, :, 1] < CAPS[0])
        tags = ["".join(map(str, banks)) for banks in SERVICE]
        pressure.extend((*key, banks, target, p[i], r[i], *refs[i, target])
                        for i, banks in enumerate(tags) for target in range(M - 1))
        memo = {}
        for name, (links, layout) in saved[-1].items():
            layout = tuple(map(tuple, layout))
            if layout not in memo:
                memo[layout] = reference_costs(layout, p/r, q, truth)
            lower, upper = memo[layout]
            costs.extend((*key, name, bank, lo, hi) for bank, lo, hi in zip(tags, lower, upper, strict=True))
            groups[family, name] += (links, lower.sum(), upper.sum())
    rows = []
    for (family, name), (links, lower, upper) in sorted(groups.items()):
        comparator = min(groups[family, "sort-no-link"][1], groups[family, "midpoint-no-link"][1])
        for cycles in (1, 5, 20):
            difference = cycles * (comparator - upper)
            paid_price = max(0., difference / links) if links else 0.
            rows.append((family, name, cycles, links, lower, upper, cycles * lower + links,
                         cycles * upper + links, paid_price))
    write_rows(out / "shared-logger-pressure.csv",
               "cohort family section banks target nominal contact fixed_head fixed_flow", pressure)
    write_rows(out / "shared-logger-service.csv", "cohort family section rule banks lower upper", costs)
    write_rows(out / "shared-logger-cost.csv",
               "family rule cycles links cycle_lower cycle_upper total_lower total_upper "
               "positive_break_even_price", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("lock", "grade"))
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=ROOT)
    args = cli.parse_args()
    {"lock": lock, "grade": grade}[args.mode](args.archive, args.output)
