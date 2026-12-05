"""Certify finite outlet-mixture regret and test held-out operating regimes."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from itertools import combinations, product
import json
from math import lcm
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from commission_information import placement_value
from overlap_regret import sections
from precision_placement import reference_panel
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, FREE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from sparse_regret_selection import SHIFT
from spe10_commission import M, TRAIN, choose, table
from spe10_commission_ablation import grade


KINDS = (SINGLE, DOUBLE)
CONTROLS = ("unconditional-midpoint", "pressure-code-midpoint")
TWO = tuple(combinations(range(8), 2))
FOUR = tuple(sorted(tuple(sorted((i + k) % 8 for i in (0, 1, 2, 4))) for k in range(8)))
SCHEDULES = {"two-bank": TWO, "four-bank": FOUR}
assert len(TWO) == 28 and len(set(FOUR)) == 8 and not (set(FOUR) & set(SHIFT))


def regime(banks):
    return min(2, sum(b == a+1 for a, b in zip(banks, banks[1:])))


def grouped_scores(schedule, measurements):
    """Build independent additive placement tables for each announced regime."""
    groups = defaultdict(list)
    for banks, (p, q, r) in zip(schedule, measurements, strict=True):
        groups[regime(banks)].append(table(LocalScore(q, p/r, PRIMARY), range(M-1)))
    result = {}
    for name, rows in sorted(groups.items()):
        terms, n = sum(rows), len(rows)
        reference = choose(terms, n, KINDS)
        result[name] = n, terms, placement_value(terms, reference, n)
    return result


def twice_cost(terms, layout, count):
    return 3 * count * (len(terms)-1) - placement_value(terms, layout, count)


def regret(groups, layout):
    return max((best-placement_value(terms, layout, count))/(2*count)
               for count, terms, best in groups.values())


def minimax_layout(groups, budget):
    """An integral unit path in the usual local-score recurrence."""
    width = len(next(iter(groups.values()))[1])
    start, end = (0, FREE), (width, FREE)
    states = [start] + [(i, p) for i in range(1, width) for p in (FREE, *KINDS) if i >= max(1, p)] + [end]
    index = {state: k for k, state in enumerate(states)}
    arcs = [(i, p, kind, i+max(1, kind))
            for i, p in states[:-1] for kind in (FREE, *KINDS) if i+max(1, kind) <= width]
    used = np.array([int(kind != FREE) for _, _, kind, _ in arcs])
    balance = np.zeros((len(states), len(arcs)+1))
    for j, (i, prev, kind, nxt) in enumerate(arcs):
        balance[index[i, prev], j] += 1
        balance[index[(nxt, kind) if nxt < width else end], j] -= 1
    flow_rhs = np.zeros(len(states))
    flow_rhs[0], flow_rhs[-1] = 1, -1

    lcm_count = lcm(*(count for count, _, _ in groups.values()))
    cost_rows, caps, total_cost = [], [], np.zeros(len(arcs), dtype=int)
    for count, terms, best in groups.values():
        arc_cost = 2 * count * used - 3 * np.array([terms[i, prev, kind] for i, prev, kind, _ in arcs])
        weight = lcm_count // count
        cost_rows.append(np.r_[weight * arc_cost, -1])
        caps.append(-weight*best)
        total_cost += arc_cost
    # One unit in the scaled worst regret dominates every possible mean tie-break.
    low_cost = min(0, int(total_cost.min()))
    high_cost = max(0, int(total_cost.max()))
    tie_span = (high_cost-low_cost) * width + 1
    matrix = np.vstack((balance, np.r_[used, 0], cost_rows))
    constraint = LinearConstraint(matrix, np.r_[flow_rhs, -np.inf, [-np.inf]*len(caps)],
                                  np.r_[flow_rhs, budget, caps])
    optimum = milp(np.r_[total_cost, tie_span], integrality=np.ones(len(arcs)+1),
                   bounds=Bounds(0, np.r_[np.ones(len(arcs)), np.inf]), constraints=constraint,
                   options={"mip_rel_gap": 0.0, "time_limit": 12.0})
    if not optimum.success:
        raise RuntimeError(optimum.message)
    selected = np.rint(optimum.x).astype(int)
    np.testing.assert_allclose(selected, optimum.x, rtol=0, atol=1e-6)
    arc_choices = {(i, prev): (kind, nxt) for (i, prev, kind, nxt), flag in zip(arcs, selected[:-1], strict=True)
                   if flag}
    groups_used = []
    node = start
    while node[0] < width:
        kind, nxt = arc_choices.pop(node)
        if kind:
            groups_used.append(tuple(range(node[0], nxt)))
        node = nxt, kind
    layout = tuple(groups_used)
    assert not arc_choices and len(layout) <= budget
    assert abs(2*lcm_count*regret(groups, layout)-selected[-1]) < 1e-8
    return layout


def check_small():
    rng = np.random.default_rng(20261205)
    for width, budget in product(range(4, 9), range(1, 4)):
        candidates = [tuple(range(i, i+size)) for i, size in product(range(width), KINDS) if i+size <= width]
        feasible = [candidate for k in range(budget+1) for candidate in combinations(candidates, k)
                    if len(set().union(*candidate)) == sum(map(len, candidate))]
        strata = {}
        for j, count in enumerate((5, 7, 12)):
            terms = rng.integers(0, 2*count+1, size=(width, 3, 3))
            best = max(placement_value(terms, choice, count) for choice in feasible)
            strata[j] = count, terms, best

        def outcome(layout):
            cost = sum(twice_cost(terms, layout, n) for n, terms, _ in strata.values())
            return regret(strata, layout), cost

        assert outcome(minimax_layout(strata, budget)) == min(map(outcome, feasible))


def nominal(make_net, schedule):
    rows = []
    for banks in schedule:
        device = make_net(banks)
        p, q = flow(device)
        rows.append((p, q, device[-1]))
    return rows


def lock(archive, out):
    check_small()
    old = {(co, f, sect): layouts for co, f, sect, layouts in
           json.loads((ROOT / "sparse-regret-selection-lock.json").read_text())}
    locked, rows = [], []
    for cohort, family, name, make_net in sections(archive):
        key = cohort, family, name
        strata = grouped_scores(TRAIN, nominal(make_net, TRAIN))
        assert set(strata) == {0, 1, 2}
        full = choose(sum(t for _, t, _ in strata.values()), len(TRAIN), KINDS)
        assert full == tuple(map(tuple, old[key]["full-calibration"]))
        robust = minimax_layout(strata, budget=8)
        assert regret(strata, robust) <= regret(strata, full)
        plans = {"mean": full, "regime-minimax": robust}
        plans.update({rule: tuple(map(tuple, old[key][rule])) for rule in CONTROLS})
        for rule, layout in plans.items():
            mean = sum(twice_cost(terms, layout, n) for n, terms, _ in strata.values()) / (2 * len(TRAIN))
            rows.append((*key, rule, len(layout), mean, regret(strata, layout)))
        locked.append((*key, plans))
    write_rows(out / "outlet-mixture-calibration.csv", "cohort family section rule meters mean_local_bill "
               "max_regime_regret", rows)
    (out / "outlet-mixture-lock.json").write_text(json.dumps(locked, separators=(",", ":")) + "\n")


def evaluate(archive, out):
    locked = json.loads((out / "outlet-mixture-lock.json").read_text())
    truth, service, gaps = [], [], []
    bills, regime_gaps = defaultdict(lambda: np.zeros(2, dtype=int)), defaultdict(list)
    for data, frozen in zip(sections(archive), locked, strict=True):
        cohort, family, name, make_net = data
        key = cohort, family, name
        assert list(key) == frozen[:3]
        plans = {rule: tuple(map(tuple, layout)) for rule, layout in frozen[-1].items()}
        for shift, schedule in SCHEDULES.items():
            ps, qs, rs, refs, labels, caps = reference_panel(make_net, schedule)
            strata = grouped_scores(schedule, zip(ps, qs, rs, strict=True))
            for rule, layout in plans.items():
                regime_gaps[family, shift, rule].append(regret(strata, layout))
                for class_id, (size, terms, best) in strata.items():
                    gap = (best-placement_value(terms, layout, size)) / (2*size)
                    gaps.append((*key, shift, class_id, size, rule, gap))
            for i, banks in enumerate(schedule):
                tags = (*key, shift, "-".join(map(str, banks)))
                truth.extend((*tags, j, *refs[i, j], caps[i], labels[i, j]) for j in range(M-1))
                grades = {layout: grade(layout, ps[i], qs[i], labels[i], rs[i])
                          for layout in sorted(set(plans.values()))}
                for rule, layout in plans.items():
                    guaranteed, witnessed = grades[layout]
                    lower = 2*len(layout) + 3*(M-1-witnessed)
                    upper = 2*len(layout) + 3*(M-1-guaranteed)
                    assert lower <= upper
                    bills[family, shift, rule] += [lower, upper]
                    service.append((*tags, regime(banks), rule, len(layout), guaranteed, witnessed, lower/2, upper/2))
    write_rows(out / "outlet-mixture-pressure.csv",
               "cohort family section holdout banks target pressure_head pressure_flow cap label", truth)
    write_rows(out / "outlet-mixture-service.csv", "cohort family section holdout banks regime rule "
               "meters guaranteed witnessed online_lower online_upper", service)
    write_rows(out / "outlet-mixture-regret.csv", "cohort family section holdout regime states rule local_regret", gaps)
    write_rows(out / "outlet-mixture-cost.csv", "family holdout rule online_lower online_upper "
               "mean_max_regime_regret max_regime_regret", [
                   (*key, low/2, high/2, np.mean(regime_gaps[key]), max(regime_gaps[key]))
                   for key, (low, high) in sorted(bills.items())
               ])


def diagnose(archive, out):
    """Split the policy-gap shift into regime mix and conditional changes."""
    primary = ("regime-minimax", "mean")
    archived = defaultdict(dict)
    with (out / "outlet-mixture-regret.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["rule"] not in primary:
                continue
            key = tuple(row[k] for k in ("cohort", "family", "section", "holdout"))
            name, count = int(row["regime"]), int(row["states"])
            # The saved decimal regret was an average of integral half-costs.
            twice_total = 2 * count * Fraction(row["local_regret"])
            integer = round(twice_total)
            assert abs(twice_total-integer) < Fraction(1, 10**9)
            archived[key][name, row["rule"]] = count, integer
    locked = json.loads((out / "outlet-mixture-lock.json").read_text())
    rows, summaries = [], defaultdict(list)
    for data, frozen in zip(sections(archive), locked, strict=True):
        cohort, family, name, make_net = data
        key = cohort, family, name
        assert list(key) == frozen[:3]
        layouts = [tuple(map(tuple, frozen[-1][rule])) for rule in primary]
        strata = grouped_scores(TRAIN, nominal(make_net, TRAIN))
        source = {g: Fraction(twice_cost(terms, layouts[0], size) -
                              twice_cost(terms, layouts[1], size), 2*size)
                  for g, (size, terms, _) in strata.items()}
        source_mean = sum(size*source[g] for g, (size, _, _) in strata.items()) / len(TRAIN)
        for shift, schedule in SCHEDULES.items():
            raw = archived[(*key, shift)]
            target = {}
            for g in {k[0] for k in raw}:
                n0, a = raw[g, primary[0]]
                n1, b = raw[g, primary[1]]
                assert n0 == n1
                target[g] = n0, Fraction(a-b, 2*n0)
            assert sum(n for n, _ in target.values()) == len(schedule)
            reweighted = sum(n*source[g] for g, (n, _) in target.items()) / len(schedule)
            realized = sum(n*d for n, d in target.values()) / len(schedule)
            lo, hi = min(source.values()), max(source.values())
            outside = int(realized > hi)-int(realized < lo)
            summary = (source_mean, reweighted, realized, reweighted-source_mean, realized-reweighted)
            rows.append((*key, shift, *map(float, summary), float(lo), float(hi), outside))
            summaries[family, shift].append((*summary, outside))
    write_rows(out / "outlet-mixture-decomposition.csv", "cohort family section holdout calibration_gap "
               "mixture_prediction target_gap mix_effect conditional_effect min_calibration_gap max_calibration_gap "
               "outside_calibration_mixture", rows)
    totals = []
    for key, values in sorted(summaries.items()):
        moments = [float(sum(v[i] for v in values) / len(values)) for i in range(5)]
        totals.append((*key, len(values), *moments, sum(v[-1] < 0 for v in values), sum(v[-1] > 0 for v in values)))
    write_rows(out / "outlet-mixture-decomposition-family.csv", "family holdout sections calibration_gap "
               "mixture_prediction target_gap mix_effect conditional_effect below_mixture_range above_mixture_range",
               totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "grade", "diagnose"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    {"lock": lock, "grade": evaluate, "diagnose": diagnose}[args.mode](args.archive, args.output)
