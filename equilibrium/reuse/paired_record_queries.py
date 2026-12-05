"""Exact reconciliation of staircase threshold counts and paid layout selection."""

import argparse
from collections import defaultdict
from functools import cache
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, permutations
import json
from pathlib import Path

import numpy as np

from cap_averaging import ERRORS, M, TRAIN, calibration, grade_report, panels, pressure_cuts
from commission_information import placement_value
from precision_placement import reference_panel
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, flow, write_rows
from saigup_meter_error import PairEnvelope
from sparse_regret_selection import KINDS, signature_optima
from spe10_commission import choose


N = len(TRAIN)
CAPS = (2., 2.)
ERROR = ERRORS[0]
NEW_BANKS = tuple(combinations(range(8), 7))
RULES = ("contender-cover", "global-cover", "contender-order")
CODES = ("unlinked", "pressure-code")
SCALAR_TOLERANCE = 16  # Integer score units. 0.345 * (2 * 24) lies between 16 and 17.


def staircase(lengths):
    """Sharp count interval and optimal records to inspect, in matrix order."""
    n = len(lengths)
    if not n:
        return 0, 0, (), ()
    profile = [i + k + 1 for i, k in enumerate(lengths)]
    i, j = profile.index(min(profile)), profile.index(max(profile))
    lower, upper = profile[j] - n, profile[i] - 1
    if i <= j:
        rows = (*range(i), *range(j + 1, n))
        cols = tuple(range(lengths[j], lengths[i]))
    else:
        rows = tuple(range(j + 1, i))
        cols = (*range(lengths[i]), *range(lengths[j], n))
    assert len(rows) + len(cols) == upper - lower
    return lower, upper, rows, cols


def remove(lengths, i, j):
    return tuple(k - (j < k) for u, k in enumerate(lengths) if u != i)


def replies(lengths):
    n = len(lengths)
    for axis in (0, 1):
        for record in range(n):
            pairs = ((record, j) if axis == 0 else (j, record) for j in range(n))
            yield tuple((remove(lengths, i, j), int(j < lengths[i])) for i, j in pairs)


@cache
def exact_depth(lengths, target, compare):
    lo, hi, _, _ = staircase(lengths)
    terminal = (hi < target or lo >= target) if compare else (hi - lo <= target)
    if terminal:
        return 0
    return 1 + min(
        max(exact_depth(after, target - score if compare else target, compare)
            for after, score in choices)
        for choices in replies(lengths)
    )


def audit(out):
    rows = []
    for n in range(1, 7):
        permutations_at_n = tuple(permutations(range(n)))
        matrices = thresholds = tolerances = one_step = 0
        for increasing in combinations_with_replacement(range(n + 1), n):
            lengths = tuple(reversed(increasing))
            lo, hi, cover_rows, cover_cols = staircase(lengths)
            brute = [sum(j < k for j, k in zip(p, lengths, strict=True)) for p in permutations_at_n]
            assert (min(brute), max(brute)) == (lo, hi)
            omitted = np.array([
                [j < k for j in range(n) if j not in cover_cols]
                for i, k in enumerate(lengths) if i not in cover_rows
            ])
            assert (np.all(omitted == omitted[:1, :]) or np.all(omitted == omitted[:, :1]))
            for a, choices in enumerate(replies(lengths)):
                after = [(lo + score, hi + score)
                         for sub, score in choices for lo, hi, *_ in (staircase(sub),)]
                assert any(u == hi and l <= lo + 1 for l, u in after)
                assert any(l == lo and u >= hi - 1 for l, u in after)
                selected = a in cover_rows if a < n else a - n in cover_cols
                if selected:
                    assert all(u - l < hi - lo for l, u in after)
                one_step += len(choices)
            if n <= 5:
                for t in range(lo + 1, hi + 1):
                    assert exact_depth(lengths, t, True) == hi - lo
                    thresholds += 1
                for v in range(hi - lo + 1):
                    assert exact_depth(lengths, v, False) == hi - lo - v
                    tolerances += 1
            matrices += 1
        rows.append((n, matrices, matrices * len(permutations_at_n), one_step, thresholds, tolerances))
    write_rows(out / "paired-record-queries-audit.csv",
               "size staircases full_pairings one_step_replies exact_threshold_tests exact_tolerance_tests", rows)


class Block:
    def __init__(self, left, right):
        self.left = tuple(key for value, key in sorted(left))
        self.right = tuple(key for value, key in sorted(right))
        left_value = np.array([value for value, key in sorted(left)])
        right_value = np.array([value for value, key in sorted(right)])
        self.lengths = tuple(map(int, (left_value[:, None] + right_value[None, :] < CAPS[0]).sum(axis=1)))
        self.confirmed = 0

    def query(self, side, index, partner):
        before = self.interval()
        if side == "left":
            i, j = index, self.right.index(partner)
        else:
            i, j = self.left.index(partner), index
        self.confirmed += int(j < self.lengths[i])
        self.lengths = remove(self.lengths, i, j)
        self.left = self.left[:i] + self.left[i+1:]
        self.right = self.right[:j] + self.right[j+1:]
        after = self.interval()
        assert before[0] <= after[0] <= after[1] <= before[1]

    def interval(self):
        lo, hi, _, _ = staircase(self.lengths)
        return self.confirmed + lo, self.confirmed + hi

    def next_record(self, cover):
        _, _, rows, cols = staircase(self.lengths)
        if not cover:
            rows, cols = range(len(self.left)), range(len(self.right))
        _, side, index = min(
            [(self.left[i], "left", i) for i in rows]
            + [(self.right[j], "right", j) for j in cols]
        )
        return side, index, (self.left if side == "left" else self.right)[index]


def crossing_positions(layout):
    return {r[0] for l, r in zip(layout, layout[1:]) if len(l) == len(r) == 2 and l[-1] + 1 == r[0]}


def plan(terms, count=N):
    return signature_optima(terms, count, (), 8)[0][-1]


def incumbent_and_rival(lower, upper):
    incumbent = plan(lower + upper, 2 * N)
    optimistic = upper.copy()
    for i in crossing_positions(incumbent):
        optimistic[i, DOUBLE, DOUBLE] = lower[i, DOUBLE, DOUBLE]
    rival = plan(optimistic)
    gap = placement_value(optimistic, rival, N) - placement_value(lower, incumbent, N)
    return incumbent, rival, int(gap)


def identity(key, boundary, side, ordinal):
    value = "|".join(map(str, ("reconcile-20261205", *key, boundary, side, ordinal)))
    return sha256(value.encode()).hexdigest()[:20]


def make_problem(key, profiles, ratio, name):
    complete, unpaired, _, details = calibration(profiles, ratio, ERROR, CAPS)
    complete = np.rint(N * complete).astype(int)
    lower_order = np.rint(N * unpaired).astype(int)
    for index, lo, hi, *_ in details:
        lower_order[index, DOUBLE, DOUBLE] -= round(N * lo)
    _, guard = pressure_cuts(np.zeros(N), np.zeros(N), ratio)
    factor = (1 + ERROR) / (1 - ERROR)
    mass = M**2 * np.minimum(1., factor * (profiles[:, :-1] + profiles[:, 1:]))**2
    tags = np.floor(16 * np.log2(ratio)).astype(int) if name == "pressure-code" else np.zeros(N, dtype=int)
    public, private = {}, {}
    for i in range(2, M - 1):
        groups = defaultdict(lambda: ([], []))
        for k, tag in enumerate(tags):
            left, right = [identity(key, i, side, k) for side in ("left", "right")]
            records = groups[int(tag)]
            records[0].append((mass[k, i-2], left))
            records[1].append((mass[k, i] + guard[k], right))
            assert left not in private and right not in private
            private[left], private[right] = right, left
        public[i] = [value for _, value in sorted(groups.items())]
    return lower_order, public, private, complete


def track(base, public, oracle, rule, key, code, purchases, snapshots):
    blocks = {i: [Block(*group) for group in groups] for i, groups in public.items()}
    lower, upper = base.copy(), base.copy()
    initial_width = 0
    for i, groups in blocks.items():
        ranges = [group.interval() for group in groups]
        lo, hi = [sum(row[k] for row in ranges) for k in (0, 1)]
        lower[i, DOUBLE, DOUBLE] += lo
        upper[i, DOUBLE, DOUBLE] += hi
        initial_width += hi - lo
    seen, recorded = 0, {}
    while True:
        incumbent, rival, bound = incumbent_and_rival(lower, upper)
        assert bound >= 0
        if not seen:
            recorded["none"] = (seen, incumbent, bound)
        if "tolerance" not in recorded and bound <= SCALAR_TOLERANCE:
            recorded["tolerance"] = (seen, incumbent, bound)
        if bound == 0:
            recorded["exact"] = (seen, incumbent, bound)
            break
        widths = upper[:, DOUBLE, DOUBLE] - lower[:, DOUBLE, DOUBLE]
        candidates = set(blocks) if rule == "global-cover" else (
            crossing_positions(incumbent) ^ crossing_positions(rival)
        )
        i = min(candidates, key=lambda index: (-widths[index], index))
        assert widths[i] > 0
        group = max(blocks[i], key=lambda b: b.interval()[1] - b.interval()[0])
        side, index, key_in = group.next_record(cover=rule != "contender-order")
        lo, hi = group.interval()
        partner = oracle[key_in]
        group.query(side, index, partner)
        lo_next, hi_next = group.interval()
        lower[i, DOUBLE, DOUBLE] += lo_next - lo
        upper[i, DOUBLE, DOUBLE] += hi_next - hi
        if rule != "contender-order":
            assert hi_next - lo_next < hi - lo
        seen += 1
        purchases.append((*key, code, rule, seen, i, side, key_in, partner, hi - lo, hi_next - lo_next, bound))
    for stop, (count, layout, bound) in recorded.items():
        snapshots.append((*key, code, rule, stop, count, initial_width, bound,
                          "|".join("-".join(map(str, g)) for g in layout)))
    return recorded


def lock(archive, out):
    purchases, snapshots, locked = [], [], []
    for cohort, family, section, make_net in panels(archive):
        key = cohort, family, section
        p, q = map(np.array, zip(*(flow(make_net(b)) for b in TRAIN), strict=True))
        ratio = p / make_net(TRAIN[0])[-1]
        plans = {}
        for code in CODES:
            base, logs, private, complete = make_problem(key, q, ratio, code)
            certified = {}
            best = plan(complete)
            assert best == choose(complete, N, KINDS)

            for rule in RULES:
                first = len(snapshots)
                stops = track(base, logs, private, rule, key, code, purchases, snapshots)
                for row, (stop, (links, layout, bound)) in zip(
                    snapshots[first:], stops.items(), strict=True
                ):
                    regret = placement_value(complete, best, N) - placement_value(complete, layout, N)
                    assert 0 <= regret <= bound
                    snapshots[first] = (*row, int(regret), int(layout == best))
                    first += 1
                    marker = "no-link" if stop == "none" else f"{rule}:{stop}"
                    if marker in certified:
                        assert certified[marker] == (links, layout)
                    certified[marker] = (links, layout)
            # Inferring the last match in each label block is free.
            buy_all = sum(len(a) - 1 for groups in logs.values() for a, _ in groups)
            certified["full-join"] = (buy_all, best)
            plans[code] = certified
        locked.append((*key, plans))
    (out / "paired-record-queries-lock.json").write_text(json.dumps(locked, separators=(",", ":")) + "\n")
    write_rows(out / "paired-record-queries-buys.csv",
               "cohort family section code rule link boundary side record partner block_before block_after prior_bound",
               purchases)
    write_rows(out / "paired-record-queries-calibration.csv",
               "cohort family section code rule stop links initial_width bound layout actual_regret matches_complete",
               snapshots)


def reference_costs(layout, pressure_ratio, q, truth):
    envelope = PairEnvelope(M, layout)
    values = np.column_stack([q[:, g].sum(axis=1) for g in layout]) if layout else q[:, :0]
    scenarios = pressure_ratio[:, None], truth, CAPS
    guaranteed = grade_report(envelope, values, ERROR, True, *scenarios)
    witnessed = np.minimum.reduce([
        grade_report(envelope, values * factor, ERROR, False, *scenarios)
        for factor in (1., 1 - ERROR, 1 + ERROR)
    ])
    lower = len(layout) + 1.5 * (M - 1 - witnessed)
    upper = len(layout) + 1.5 * (M - 1 - guaranteed)
    assert np.all(lower <= upper)
    return lower, upper


def grade(archive, out):
    locked = json.loads((out / "paired-record-queries-lock.json").read_text())
    costs, pressure = [], []
    summary = defaultdict(lambda: np.zeros(3))
    for data, saved in zip(panels(archive), locked, strict=True):
        cohort, family, section, make_net = data
        assert saved[:3] == [cohort, family, section]
        key = (cohort, family, section)
        p, q, r, refs, _, _ = reference_panel(make_net, NEW_BANKS)
        truth = (refs - p[:, None, None]) * M**2 / r[:, None, None]
        assert np.array_equal(truth[:, :, 0] < CAPS[0], truth[:, :, 1] < CAPS[0])
        tags = ["".join(map(str, banks)) for banks in NEW_BANKS]
        pressure.extend((*key, banks, target, p[i], r[i], *refs[i, target])
                        for i, banks in enumerate(tags) for target in range(M - 1))
        cache = {}
        for code, methods in saved[-1].items():
            for name, (links, groups) in methods.items():
                layout = tuple(map(tuple, groups))
                if layout not in cache:
                    cache[layout] = reference_costs(layout, p/r, q, truth)
                lower, upper = cache[layout]
                for banks, lo, hi in zip(tags, lower, upper, strict=True):
                    costs.append((*key, code, name, banks, lo, hi))
                summary[family, code, name] += (links, lower.sum(), upper.sum())
    write_rows(out / "paired-record-queries-pressure.csv",
               "cohort family section banks target nominal contact fixed_head fixed_flow", pressure)
    write_rows(out / "paired-record-queries-service.csv",
               "cohort family section code rule banks lower upper", costs)
    bills = []
    for (family, code, method), (charge, lo, hi) in sorted(summary.items()):
        base = summary[family, code, "no-link"]
        for cycles in (1, 5):
            saving = cycles * (base[1] - hi)
            price = saving / charge if charge and saving > 0 else 0.
            bills.append((family, code, method, cycles, charge, lo, hi, cycles*lo+charge, cycles*hi+charge,
                          price))
    write_rows(out / "paired-record-queries-cost.csv",
               "family code rule cycles links cycle_lower cycle_upper total_lower total_upper "
               "break_even_link_price_vs_no_link", bills)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("audit", "lock", "grade"))
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--output", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.mode == "audit":
        audit(args.output)
    elif args.archive is None:
        cli.error("lock and grade require --archive")
    else:
        {"lock": lock, "grade": grade}[args.mode](args.archive, args.output)
