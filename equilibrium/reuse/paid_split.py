"""Qualify a meter installation from a paid finite catalogue of noisy flow readings."""

import argparse
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from aquifer_commission import plates as aquifer_plates
from commission_information import placement_value
from saigup_inlet import ROOT, fixed_flux, fixed_head, service
from saigup_layout_transfer import DOUBLE, FREE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from spe10_commission import M, TEST, TRAIN, assemble_plate, choose, fields, network, table
from spe10_commission_ablation import grade

PLATES = ((9, 76, 17), (27, 142, 26), (43, 76, 17), (55, 142, 26), (69, 76, 17), (81, 142, 26))
TARGETS = np.arange(M - 1)
KINDS = (SINGLE, DOUBLE)
T = (1 + PRIMARY) / (1 - PRIMARY)
# Fixed-head numerical residuals are checked separately at grading.
REGRET_LIMIT = 0.01 * (M - 1) * 1.5


def action(left, right):
    return 1 + 3 * left + right


def layout_actions(groups):
    mapping = {g[0]: len(g) for g in groups}
    choices = np.empty(M - 1, dtype=int)
    i, prev = 0, FREE
    while i < M:
        kind = mapping.get(i, FREE)
        if i:
            choices[i - 1] = action(prev, kind)
        if kind == DOUBLE:
            choices[i] = 0
        i, prev = i + max(1, kind), kind
    return choices


def path_table(features):
    terms = np.zeros((M, 3, 3), dtype=int)
    terms[:-1, :, DOUBLE] += features[:, :1]
    terms[1:] += features[:, 1:].reshape(M - 1, 3, 3)
    return terms


def support():
    uses = np.zeros((M - 1, 10, M // 2), dtype=int)
    for j in TARGETS:
        uses[j, 0, [j // 2, (j + 1) // 2]] = 1
        for left in (FREE, SINGLE, DOUBLE):
            for right in (FREE, SINGLE, DOUBLE):
                ports = [*range(j + 1 - left, j + 1), *range(j + 1, j + 1 + right)]
                for k in ports:
                    if 0 <= k < M:
                        uses[j, action(left, right), k // 2] = 1
    return uses


USES = support()


def measured_interval(values):
    return values / (1 + PRIMARY), values / (1 - PRIMARY)


@dataclass
class Record:
    """An observable interval for each single port and adjacent two-port sum."""

    lower: np.ndarray
    upper: np.ndarray
    pair_lower: np.ndarray
    pair_upper: np.ndarray
    ratios: np.ndarray

    @classmethod
    def from_singles(cls, reports, ratios):
        lower, upper = measured_interval(reports)
        return cls(lower, upper, lower[:, :-1] + lower[:, 1:], upper[:, :-1] + upper[:, 1:], ratios)

    @classmethod
    def from_sums(cls, totals, left_reads, ratios):
        # NaN denotes an unpurchased read. Only paid left constituents enter the bounds.
        sl, su = measured_interval(totals)
        ll, lu = measured_interval(left_reads)
        ll = np.nan_to_num(ll, nan=0.0)
        lu = np.fmin(lu, su)
        lower = np.empty((len(totals), M))
        upper = np.empty_like(lower)
        lower[:, ::2], upper[:, ::2] = ll, lu
        lower[:, 1::2], upper[:, 1::2] = np.maximum(0, sl - lu), np.maximum(0, su - ll)
        pair_lower, pair_upper = lower[:, :-1] + lower[:, 1:], upper[:, :-1] + upper[:, 1:]
        pair_lower[:, ::2], pair_upper[:, ::2] = sl, su
        return cls(lower, upper, pair_lower, pair_upper, ratios)

    def indicators(self):
        """Enclose each binary local pressure decision over all compatible records."""
        n = len(self.ratios)
        shape = (n, M - 1, 10)
        guaranteed = np.zeros(shape, dtype=int)
        possible = np.zeros(shape, dtype=int)
        guard = 2e-9 * self.ratios[:, None]
        excess = 2 / M**2
        admit = excess - guard
        reject = 2 * self.ratios[:, None] * (excess + guard) / (self.ratios[:, None] + excess + guard)

        def indicators(lmin, lmax, umin, umax):
            return (lmin > reject) | (umax < admit), (lmax > reject) | (umin < admit)

        mass_low, mass_high = self.pair_lower, self.pair_upper
        guaranteed[:, :, 0], possible[:, :, 0] = indicators(
            (mass_low / T) ** 2 / 2,
            (mass_high / T) ** 2 / 2,
            np.minimum(1, mass_low * T) ** 2,
            np.minimum(1, mass_high * T) ** 2,
        )

        # Each block contributes the extrema of its lower endpoint (reject)
        # and of its upper endpoint (pass). A partial pair has zero lower endpoint.
        def endpoints(kind, starts):
            if kind == FREE:
                return (0, 0, 1, 1)
            if kind == DOUBLE:
                lo, hi = self.pair_lower[:, starts], self.pair_upper[:, starts]
                return (0, 0, np.minimum(1, lo * T) ** 2, np.minimum(1, hi * T) ** 2)
            lo, hi = self.lower[:, starts], self.upper[:, starts]
            return (lo**2 / T**2, hi**2 / T**2, np.minimum(1, lo * T) ** 2, np.minimum(1, hi * T) ** 2)

        for left in (FREE, SINGLE, DOUBLE):
            for right in (FREE, SINGLE, DOUBLE):
                js = TARGETS[(TARGETS + 1 >= max(1, left)) & (TARGETS + 1 + max(1, right) <= M)]
                x = endpoints(left, js + 1 - max(1, left))
                y = endpoints(right, js + 1)
                low, high = indicators(*(a + b for a, b in zip(x, y, strict=True)))
                k = action(left, right)
                guaranteed[:, js, k], possible[:, js, k] = low, high
        return guaranteed, possible


def decision(low, high, *, midpoint=False):
    n = len(low)
    base, top = low.sum(axis=0), high.sum(axis=0)
    terms = path_table(base)
    layout = choose(path_table(base + top), 2 * n, KINDS) if midpoint else choose(terms, n, KINDS)
    fixed = layout_actions(layout)
    top[TARGETS, fixed] = base[TARGETS, fixed]
    rival_terms = path_table(top)
    rival = choose(rival_terms, n, KINDS)
    bound = (placement_value(rival_terms, rival, n) - placement_value(terms, layout, n)) / (2 * n)
    assert bound >= 0
    return layout, bound, fixed, layout_actions(rival)


TRANSFER = ((11, 91, 5), (29, 157, 32), (45, 91, 5), (57, 157, 32), (71, 91, 5), (82, 157, 32))


def study_plates(archive, family):
    if family in ("primary", "SPE10"):
        raw = fields(archive)
        for plate in PLATES if family == "primary" else TRANSFER:
            yield plate, partial(network, raw, plate)
    else:
        for site, name, gx, gy in aquifer_plates(origin_divisor=4):
            if site == family:
                yield (name,), partial(assemble_plate, gx, gy)


def select_batch(method, step, uncertain, incumbent, rival, unread, static):
    n = len(unread)
    priority = np.zeros(unread.shape, dtype=int)
    if method in ("active", "targeted"):
        differ = incumbent != rival
        for choices in (incumbent, rival):
            priority += (uncertain[:, TARGETS, choices] * differ) @ USES[TARGETS, choices]
    if method in ("active", "fixed"):
        return np.arange(n), np.argmax(np.where(unread, priority, -1), axis=1)
    ambiguity = uncertain.reshape(n, -1) @ USES.reshape(-1, M // 2)
    if method == "static" and step == 0:
        static[:] = ambiguity
    if method in ("static", "random"):
        ambiguity = static
    available = np.flatnonzero(unread)
    order = np.lexsort((available, -ambiguity.flat[available], -priority.flat[available]))
    return np.unravel_index(available[order[:12]], unread.shape)


def commission(archive, out, family, prefix):
    locks, traces, purchases, timings = [], [], [], []
    for plate, make_net in study_plates(archive, family):
        start = perf_counter()
        qs, ratios = [], []
        for banks in TRAIN:
            net = make_net(banks)
            p, q = flow(net)
            qs.append(q)
            ratios.append(p / net[-1])
        q, ratios = np.array(qs), np.array(ratios)
        n = len(q)
        sign = (-1.0) ** (np.arange(n)[:, None] + np.arange(M // 2))
        totals = (q[:, ::2] + q[:, 1::2]) * (1 + PRIMARY * sign)
        left_source = q[:, ::2] * (1 - PRIMARY * sign)
        direct = q * (1 + PRIMARY * (-1.0) ** (np.arange(n)[:, None] + np.arange(M)))
        rules = {}
        methods = (
            ("active", "fixed")
            if family == "primary"
            else ("targeted", "static", "refresh", "random", "active")
        )
        for method in methods:
            static = np.zeros(totals.shape, dtype=int)
            if method == "random":
                static[:] = np.random.default_rng(20261202).permutation(totals.size).reshape(totals.shape)
            bought = np.full_like(totals, np.nan)
            for step in range(totals.size + 1):
                info = Record.from_sums(totals, bought, ratios)
                low, high = info.indicators()
                layout, bound, fixed, rival = decision(low, high)
                setup = int(totals.size + n + np.isfinite(bought).sum())
                traces.append((plate[0], method, step, setup, bound, len(layout)))
                if bound <= REGRET_LIMIT or np.isfinite(bought).all():
                    rules[method] = dict(meters=layout, setup=setup, bound=bound)
                    break
                unread = np.isnan(bought)
                states, pairs = select_batch(method, step, high - low, fixed, rival, unread, static)
                assert unread[states, pairs].all()
                bought[states, pairs] = left_source[states, pairs]
                for k, group in zip(states, pairs, strict=True):
                    purchases.append((plate[0], method, step + 1, k, int(group), bought[k, group]))
        for method, rows in (("dense", n), ("pilot", 1)):
            low, high = Record.from_singles(direct[:rows], ratios[:rows]).indicators()
            layout, bound, _, _ = decision(low, high)
            rules[method] = dict(meters=layout, setup=(M + 1) * rows, bound=bound)
        rules["zero"] = dict(meters=(), setup=0, bound=None)
        locks.append(dict(plate=plate, rules=rules))
        timings.append((plate[0], perf_counter() - start))
    (out / f"{prefix}-lock.json").write_text(json.dumps(locks, sort_keys=True, indent=1) + "\n")
    write_rows(
        out / f"{prefix}-trace.csv", "layer method round paid_reports regret_bound meter_count", traces
    )
    write_rows(
        out / f"{prefix}-purchases.csv", "layer method round calibration_index pair left_read", purchases
    )
    write_rows(out / f"{prefix}-setup-times.csv", "layer suite_s", timings)


def evaluate(archive, lock, out, family, prefix):
    summary, pressures, setup, times = [], [], [], []
    for (plate, make_net), item in zip(
        study_plates(archive, family), json.loads(lock.read_text()), strict=True
    ):
        assert list(plate) == item["plate"]
        oracle = []
        for banks in TRAIN:
            net = make_net(banks)
            p, q = flow(net)
            oracle.append(table(LocalScore(q, p / net[-1], PRIMARY), TARGETS))
        for name, config in item["rules"].items():
            rows = 1 if name == "pilot" else len(TRAIN)
            terms = sum(oracle[:rows])
            optimum = choose(terms, rows, KINDS)
            gap = (
                placement_value(terms, optimum, rows) - placement_value(terms, config["meters"], rows)
            ) / (2 * rows)
            if config["bound"] is not None:
                assert 0 <= gap <= config["bound"] + 1e-10
            setup.append((plate[0], name, rows, config["setup"], config["bound"], gap))
        for banks in TEST:
            net = make_net(banks)
            a, b, g, src, m, r = net
            p, q = flow(net)
            ref = fixed_head(a, b, g, src)
            cap = ref + 2 * r / m**2
            _, op, _, _, op_labels, _, _, elapsed = service(net, "full", 0, False, 1, 2)
            bank = "-".join(map(str, banks))
            times.append((plate[0], bank, elapsed))
            labels = []
            for j in TARGETS:
                changed = g.copy()
                changed[j : j + 2] *= 0.5
                h = fixed_head(a, b, changed, src)
                f = fixed_flux(a, b, changed, src)[0][src]
                np.testing.assert_allclose([f, op[j]], h, rtol=2e-8, atol=0)
                y = 1 if h <= cap else -1
                assert y == (1 if f <= p + 2 * r / m**2 else -1) == op_labels[j]
                labels.append(y)
                pressures.append((plate[0], bank, j, h, f, cap, y))
            cache = {}
            for name, config in item["rules"].items():
                groups = tuple(map(tuple, config["meters"]))
                if groups not in cache:
                    cache[groups] = grade(groups, p, q, np.array(labels), r)
                lo, hi = cache[groups]
                summary.append((plate[0], bank, name, config["setup"], len(groups), lo, hi))
    write_rows(out / f"{prefix}-grades.csv", "layer banks rule setup meters guaranteed witnessed", summary)
    write_rows(
        out / f"{prefix}-pressures.csv", "layer banks target fixed_head fixed_flux cap label", pressures
    )
    write_rows(
        out / f"{prefix}-regret.csv",
        "layer rule calibration_states setup certified_upper actual_regret",
        setup,
    )
    write_rows(out / f"{prefix}-service.csv", "layer banks rank_two_s", times)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["lock", "grade"])
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--lock-file", type=Path)
    p.add_argument("--family", choices=("primary", "SPE10", "Herten", "Descalvado"), default="primary")
    args = p.parse_args()
    prefix = "paid-split" if args.family == "primary" else "targeted-split-" + args.family.lower()
    if args.mode == "lock":
        commission(args.archive, args.output, args.family, prefix)
    else:
        evaluate(
            args.archive, args.lock_file or ROOT / (prefix + "-lock.json"), args.output, args.family, prefix
        )
