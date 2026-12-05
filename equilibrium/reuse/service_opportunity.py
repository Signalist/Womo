"""Nominal-only lower bounds on the best static layout's recurring cost."""

import argparse
from collections import defaultdict
import csv
from functools import cache
import json
from pathlib import Path

import numpy as np

from cap_averaging import panels
from commission_information import placement_value
from paired_record_queries import CAPS, ERROR
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, FREE, SINGLE, flow, optimize_path, write_rows
from saigup_meter_error import PairEnvelope, bounds
from shared_logger import SERVICE
from sparse_regret_selection import enumerate_layouts


KINDS = (FREE, SINGLE, DOUBLE)
SIGNS = (0, 1, -1)
PATTERNS = ("center", "high", "low")
GUARD = 2e-12


def covered_prefix(q, budget):
    """Maximal nominal mass covered by at most k meters on each prefix."""
    rows, m = q.shape
    best = np.zeros((m + 1, budget + 1, rows))
    for end in range(1, m + 1):
        best[end] = best[end-1]
        for width in (SINGLE, DOUBLE):
            if width <= end:
                added = q[:, end-width:end].sum(axis=1)
                best[end, 1:] = np.maximum(best[end, 1:], best[end-width, :-1] + added)
    return best


class Reserve:
    def __init__(self, q, budget):
        self.q = q
        self.budget = budget
        self.left = covered_prefix(q, budget)
        self.right = covered_prefix(q[:, ::-1], budget)[::-1]
        self.common = np.maximum(0., 1 - self.left[-1] - GUARD)

    @cache
    def after(self, first, last, groups, conditioned):
        if not conditioned:
            return self.common
        mass = sum((self.q[:, a:b].sum(axis=1) for a, b in groups), np.zeros(len(self.q)))
        reserve = self.common.copy()
        for k in range(len(groups), self.budget + 1):
            remaining = k - len(groups)
            rest = np.max(self.left[first, :remaining+1] + self.right[last, remaining::-1], axis=0)
            reserve[k] = np.maximum(0., 1 - rest - mass - GUARD)
            assert np.all(reserve[k] >= self.common[k] - 4e-15)
        return reserve


@cache
def projector(span, relative_groups):
    # One additional non-target unread port can absorb any leftover local mass.
    return PairEnvelope(span + 1, [tuple(range(a, b)) for a, b in relative_groups])


def pressure_mask(elo, ehi, p, r, cap, optimistic=False):
    if optimistic:
        # Outward uncertainty in the numerical construction must favor the
        # hypothetical competitor, whose certification count we upper-bound.
        elo = elo + GUARD
        ehi = np.maximum(0., ehi - GUARD)
    denominator = 1 - r * elo / (2 * p)
    assert np.all(denominator > 0)
    reject = p / denominator > cap + 2e-9 * p
    passed = p + r * ehi < cap - 2e-9 * p
    return passed, reject


def local_counts(cover, p, r, cap, first, last, groups, target, conditioned):
    """Upper-bound the certificate using a subset of compatible allocations."""
    reserve = cover.after(first, last, groups, conditioned)
    centers = np.stack([cover.q[:, a:b].sum(axis=1) for a, b in groups], axis=1) if groups else cover.q[:, :0]
    total = reserve + centers.sum(axis=1)
    if not groups:
        elo = np.zeros_like(reserve)
        ehi = reserve**2
        passed, reject = pressure_mask(elo, ehi, p, r, cap, optimistic=True)
        return np.broadcast_to((passed | reject).sum(axis=-1), (3, cover.budget + 1))

    groups_relative = tuple((a-first, b-first) for a, b in groups)
    envelope = projector(last-first, groups_relative)
    scale = np.where(total > 0., total, 1.)
    mass = centers[None, None, :, :] * (1 + ERROR * np.array(SIGNS))[:, None, None, None]
    packed = (mass / scale[None, :, :, None]).reshape(-1, len(groups))
    lower, upper = envelope.energy(*bounds(packed, ERROR, "relative", False))
    shape = 3, cover.budget + 1, len(p)
    elo = lower[:, target - first].reshape(shape) * total**2
    ehi = upper[:, target - first].reshape(shape) * total**2
    passed, reject = pressure_mask(elo, ehi, p, r, cap, optimistic=True)
    return (passed | reject).sum(axis=-1)


def local_terms(cover, p, r, cap):
    m = cover.q.shape[1]
    shape = (2, 3, cover.budget + 1, m, 3, 3)
    scores = np.zeros(shape, dtype=int)
    for i in range(m):
        for current in KINDS:
            end = i + max(1, current)
            if end > m:
                continue
            internal = np.array([
                local_counts(cover, p, r, cap, i, end, ((i, end),), i, conditioned)
                for conditioned in (False, True)
            ]) if current == DOUBLE else 0
            for prior in KINDS:
                if i == 0:
                    scores[:, :, :, i, prior, current] = internal
                    continue
                start = i - max(1, prior)
                if start < 0:
                    continue
                groups = ((start, i),) * bool(prior) + ((i, end),) * bool(current)
                crossing = np.array([
                    local_counts(cover, p, r, cap, start, end, groups, i-1, conditioned)
                    for conditioned in (False, True)
                ])
                scores[:, :, :, i, prior, current] = internal + crossing
    return scores


def nominal_bill(p, q, r, cap, layout):
    m = q.shape[1]
    envelope = PairEnvelope(m, layout)
    z = np.column_stack([q[:, g].sum(axis=1) for g in layout]) if layout else q[:, :0]
    replies = [bounds(z, ERROR, "relative", True)]
    replies += [bounds(z * (1 + sign * ERROR), ERROR, "relative", False) for sign in SIGNS]
    decisions = []
    for low, high in replies:
        elo, ehi = envelope.energy(low, high)
        passed, reject = pressure_mask(elo, ehi, p[:, None], r, cap[:, None])
        assert not np.any(passed & reject)
        decisions.append(passed.astype(np.int8) - reject.astype(np.int8))
    certified = np.count_nonzero(decisions[0], axis=1)
    witnessed = np.min([np.count_nonzero(d, axis=1) for d in decisions[1:]], axis=0)
    assert np.all(certified <= witnessed)
    lower2 = 2 * len(layout) + 3 * (m - 1 - witnessed)
    upper2 = 2 * len(layout) + 3 * (m - 1 - certified)
    return lower2, upper2, decisions


def best_by_budget(terms, m, states):
    options = []
    for budget in range(terms.shape[1]):
        patterns = []
        for j, by_mode in enumerate(terms[:, budget]):
            count, _, layout = optimize_path(m, budget, (SINGLE, DOUBLE),
                                             lambda i, a, b: int(by_mode[i, a, b]))
            bill2 = 2 * budget * states + 3 * ((m-1) * states - count)
            patterns.append((bill2, j, layout))
        bound, sign, nomination = max(patterns, key=lambda item: (item[0], -item[1]))
        options.append((bound, budget, sign, nomination))
    return min(options), options


def audit_small(out):
    rng = np.random.default_rng(20261205)
    checks = []
    count_signs = defaultdict(int)
    for fixture in range(8):
        m, states, max_meters = 9 + fixture % 2, 3, 3
        q = rng.random((states, m))
        q /= q.sum(axis=1, keepdims=True)
        p, r = np.ones(states), 1.8
        excess = np.array((0.3, 2., 7.)) * (1 + fixture/40)
        cap = p + r * excess / (m*m)
        coverage = Reserve(q, max_meters)
        scores = local_terms(coverage, p, r, cap)
        layouts = enumerate_layouts(m, max_meters)
        exact_cost = np.inf
        best_ub = np.inf
        for layout in layouts:
            lower, upper, witness = nominal_bill(p, q, r, cap, layout)
            exact_cost = min(exact_cost, lower.sum())
            best_ub = min(best_ub, upper.sum())
            k = len(layout)
            for j, decisions in enumerate(witness[1:]):
                count = np.count_nonzero(decisions)
                count_signs["passes"] += np.count_nonzero(decisions == 1)
                count_signs["rejects"] += np.count_nonzero(decisions == -1)
                for variant in range(2):
                    upper_count = (placement_value(scores[variant, j, k], layout, states) + 2*states*k)//3
                    assert upper_count >= count
            assert all(np.all(np.isin(x, (-1, 0, 1))) for x in witness)
        (unconditional, *_), _ = best_by_budget(scores[0], m, states)
        (conditional, *_), _ = best_by_budget(scores[1], m, states)
        assert unconditional <= conditional <= exact_cost <= best_ub
        checks.append((fixture, m, len(layouts), unconditional, conditional, exact_cost, best_ub))
    assert count_signs["passes"] > 0 and count_signs["rejects"] > 0
    write_rows(out / "service-opportunity-small.csv",
               "fixture ports layouts unconditioned_halfunits conditioned_halfunits "
               "exhaustive_witness_halfunits exhaustive_guarantee_halfunits", checks)


def one_layout(p, q, r, cap, layout):
    lo, hi, certs = nominal_bill(p, q, r, cap, layout)
    return {"layout": layout, "lower2": lo.tolist(), "upper2": hi.tolist(),
            "certificates": [x.tolist() for x in certs]}


def nominal(archive, out):
    audit_small(out)
    saved = json.loads((ROOT / "shared-logger-lock.json").read_text())
    records, budget_rows, frozen = [], [], []
    for original, row in zip(panels(archive), saved, strict=True):
        co, family, section, make_net = original
        key = (co, family, section)
        assert row[:3] == list(key)
        reference = tuple(map(tuple, row[-1]["sort-no-link"][1]))
        p, q = map(np.array, zip(*(flow(make_net(banks)) for banks in SERVICE), strict=True))
        q /= q.sum(axis=1, keepdims=True)
        r = make_net(SERVICE[0])[-1]
        m, n = q.shape[1], len(p)
        cap = p + r * CAPS[0] / m**2
        cover = Reserve(q, 8)
        top = local_terms(cover, p, r, cap)
        loose, loose_details = best_by_budget(top[0], m, n)
        tight, details = best_by_budget(top[1], m, n)
        assert int(loose[0]) <= int(tight[0])
        comparisons = {
            "reference": one_layout(p, q, r, cap, reference),
            "nominee": one_layout(p, q, r, cap, tight[3]),
        }
        ref, nominee = comparisons["reference"], comparisons["nominee"]
        ref_lo, ref_hi = (sum(ref[x]) for x in ("lower2","upper2"))
        nominee_lo, nominee_hi = (sum(nominee[x]) for x in ("lower2","upper2"))
        assert tight[0] <= min(ref_lo, nominee_lo)
        lower_gain = max(0, ref_lo - nominee_hi)
        upper_gain = ref_hi - tight[0]
        records.append((*key, int(loose[0]), int(tight[0]), ref_lo, ref_hi,
                        nominee_lo, nominee_hi, lower_gain, upper_gain, int(20 * tight[0] > 19 * ref_hi),
                        int(5 * upper_gain < 2), int(tight[1]), PATTERNS[tight[2]]))
        for (loose2, _, _, _), (tight2, count, mode, groups) in zip(loose_details, details, strict=True):
            assert loose2 <= tight2
            budget_rows.append((*key, count, int(loose2), int(tight2), PATTERNS[mode],
                                "|".join("-".join(map(str, g)) for g in groups)))
        frozen.append((*key, {"p": p.tolist(), "r": float(r), "comparisons": comparisons}))
    write_rows(out / "service-opportunity-sections.csv",
               "cohort family section unconditioned_halfunits all_layouts_lower_halfunits "
               "reference_lower_halfunits reference_upper_halfunits nominee_lower_halfunits "
               "nominee_upper_halfunits attained_saving_halfunits possible_saving_halfunits "
               "exclude_5pct exclude_one_credit_over_5 nominee_budget nominee_pattern", records)
    write_rows(out / "service-opportunity-budgets.csv",
               "cohort family section meters unconditioned_halfunits conditioned_halfunits pattern layout",
               budget_rows)
    (out / "service-opportunity-lock.json").write_text(json.dumps(frozen, separators=(",", ":")) + "\n")


def audit_pressure(output):
    frozen = json.loads((output / "service-opportunity-lock.json").read_text())
    truth = {}
    with (ROOT / "shared-logger-pressure.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ("cohort", "family", "section", "banks", "target"))
            assert key not in truth
            truth[key] = tuple(float(row[k]) for k in ("nominal", "contact", "fixed_head", "fixed_flow"))
    prices = {}
    with (ROOT / "shared-logger-service.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["rule"] != "sort-no-link":
                continue
            key = tuple(row[k] for k in ("cohort", "family", "section", "banks"))
            assert key not in prices
            prices[key] = float(row["lower"]), float(row["upper"])
    seen = []
    for *key, facts in frozen:
        r, p = facts["r"], np.array(facts["p"])
        banks = ["".join(map(str, b)) for b in SERVICE]
        panel = np.array([[truth.pop((*key, b, str(j))) for j in range(M-1)] for b in banks])
        np.testing.assert_allclose(panel[:, :, 0], np.broadcast_to(p[:, None], (len(p), M-1)), rtol=3e-9)
        np.testing.assert_allclose(panel[:, :, 1], r, rtol=1e-12)
        np.testing.assert_allclose(panel[:, :, 2], panel[:, :, 3], rtol=2e-8)
        cap = p + r * CAPS[0] / M**2
        labels = np.where(panel[:, :, 2:] < cap[:, None, None], 1, -1)
        np.testing.assert_array_equal(labels[:, :, 0], labels[:, :, 1])
        for rule, result in facts["comparisons"].items():
            d = np.array(result["certificates"])
            assert np.all((d == 0) | (d == labels[None, :, :, 0]))
            lower = np.array(result["lower2"]) / 2
            upper = np.array(result["upper2"]) / 2
            if rule == "reference":
                old = np.array([prices.pop((*key, b)) for b in banks])
                np.testing.assert_array_equal(np.column_stack([lower, upper]), old)
            for i, tag in enumerate(banks):
                seen.append((*key, tag, rule, lower[i], upper[i], int(np.count_nonzero(d[0, i]))))
    assert not truth and not prices
    write_rows(output / "service-opportunity-audit.csv",
               "cohort family section banks rule witnessed_cost guaranteed_cost guaranteed_verdicts", seen)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("nominal", "audit"))
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--output", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.mode == "audit":
        audit_pressure(args.output)
    elif args.archive is None:
        cli.error("nominal mode requires --archive")
    else:
        nominal(args.archive, args.output)
