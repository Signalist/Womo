"""Infer outlet-closure transfer from source pressure and nine inlet profiles."""

import argparse
from collections import defaultdict
from fractions import Fraction as F
from functools import partial
from itertools import combinations
import json
from math import prod
from pathlib import Path

import numpy as np

from overlap_regret import sections
from precision_placement import reference_panel
from saigup_inlet import ROOT, fixed_head
from saigup_layout_transfer import DOUBLE, PRIMARY, SINGLE, LocalScore, flow, write_rows
from spe10_commission import M, choose, table
from spe10_commission_ablation import grade

BANKS = tuple(range(8))
CLOSED_PAIRS = tuple(combinations(BANKS, 2))
CALIBRATION = ((), *((i,) for i in BANKS), *CLOSED_PAIRS)
SERVICE = {name: tuple(combinations(BANKS, count)) for name, count in
           (("five-open", 3), ("one-open", 7))}
STRESSES = ("exact", "additive", "offset-0.025", "parity-0.025", "offset-0.25", "parity-0.25")
CONTROLS = ("full-calibration", "pressure-code-midpoint")


def banks_open(closed):
    return tuple(i for i in BANKS if i not in closed)


def shared_manifold(make_net, opened):
    """Keep the shut bank behind its outlet valve at a floating common head."""
    a, b, g, src, m, r = make_net(opened)
    closed = tuple(i for i in BANKS if i not in opened)
    new_src = src + len(closed)
    old_terminal = np.arange(src + 2)
    old_terminal[-2:] = (new_src, new_src + 1)
    closed_cells = [src - m + 3*i + k for i in closed for k in range(3)]
    return (np.r_[old_terminal[a], np.asarray(closed_cells, dtype=int)],
            np.r_[old_terminal[b], np.repeat(np.arange(src, new_src), 3)],
            np.r_[g, np.full(3*len(closed), 1/r)], new_src, m, r)


def read_calibration(make_net):
    pressure, inlet = [], []
    for closed in CALIBRATION:
        net = make_net(banks_open(closed))
        p, q = flow(net)
        pressure.append(p)
        if len(closed) <= 1:
            inlet.append(q)
    return np.array(pressure), np.array(inlet), net[-1]


def fit(pressure, inlet, kind):
    if kind in ("exact", "additive"):
        shift = 0.
    else:
        mode, level = kind.split("-")
        error = float(level) / 100
        signs = [1 if not c else -1 for c in CALIBRATION] if mode == "offset" else [
            (-1)**sum(i+1 for i in c) for c in CALIBRATION]
        shift = error * np.array(signs)
    g = 1 / (pressure * (1 + shift))
    single = g[0] - g[1:9]
    if min(single) <= 0:
        return None, "single-monotonicity"
    diagonal = 1 / single
    coupling = np.diag(diagonal)
    if kind != "additive":
        for (i, j), d in zip(CLOSED_PAIRS, g[0]-g[9:], strict=True):
            if d < max(single[i], single[j]):
                return None, "pair-monotonicity"
            cross = (1 - np.sqrt((d/single[i]-1) * (d/single[j]-1))) / d
            if cross > 1e-8 * min(diagonal[i], diagonal[j]):
                return None, "off-diagonal"
            coupling[i, j] = coupling[j, i] = min(cross, 0.)
        if np.linalg.eigvalsh(coupling)[0] <= 0:
            return None, "positive-definiteness"
    current = inlet * g[:9, None]
    derivative = (current[1:] - current[0]) / single[:, None]
    return (float(g[0]), current[0].tolist(), derivative.tolist(), coupling.tolist()), ""


def predict(model, schedule):
    g0, base, derivative, coupling = model
    base, derivative, coupling = map(np.asarray, (base, derivative, coupling))
    rows = []
    for closed in schedule:
        z = np.linalg.solve(coupling[np.ix_(closed, closed)], np.ones(len(closed)))
        g = g0 - z.sum()
        current = base + z @ derivative[list(closed)]
        if g <= 0 or current.min() < -1e-9*g:
            return None, "invalid-prediction"
        q = current / g
        np.testing.assert_allclose(q.sum(), 1., atol=1e-7, rtol=0.)
        rows.append((1/g, q))
    return rows, ""


def scores(profiles, r):
    return sum(table(LocalScore(q, p/r, PRIMARY), range(M-1)) for p, q in profiles)


def fixture():
    """Stars with two modes per world and symmetry across each bank."""
    modes = (1, 2, 3, 4)
    weight = {t: F(prod(-t-k for k in (6, 7, 8)), prod(s-t for s in modes if s != t)) for t in modes}
    rows = []
    for k in range(1, 9):
        conductances = []
        for side in (1, -1):
            star = [(t, side*w) for t, w in weight.items() if side*w > 0]
            assert len(star) == 2
            exact = sum(w * F(k, k+t) for t, w in star)
            # The 24 equal series inlet contacts feed a common plenum.
            a, b, g = [3]*24, [2]*24, [1.]*24
            for i, (t, w) in enumerate(star):
                a.extend((2, *([i]*k)))
                b.extend((i, *([4]*k)))
                g.extend((float(w), *([float(w/t)]*k)))
            p, q = flow((np.array(a), np.array(b), np.array(g), 3, 24, 1.))
            np.testing.assert_allclose(q, 1/24, atol=1e-12)
            np.testing.assert_allclose(p, fixed_head(a, b, np.array(g), 3), rtol=2e-8)
            np.testing.assert_allclose(p, F(1, 24) + float(1/exact), rtol=2e-8)
            conductances.append(exact)
        first, second = conductances
        expected = F(k*prod(k-j for j in (6, 7, 8)), prod(k+t for t in modes))
        assert first-second == expected
        rows.append((k, first, second, expected))
    return rows


def lock(archive, out):
    write_rows(out / "outlet-response-stars.csv", "open_banks inner_conductance_a inner_conductance_b difference",
               fixture())
    old = {(co, f, sect): layouts for co, f, sect, layouts in
           json.loads((ROOT / "sparse-regret-selection-lock.json").read_text())}
    locked, setup, consistency = [], [], []
    for cohort, family, name, make_net in sections(archive):
        key = cohort, family, name
        sealed = read_calibration(make_net)
        floating = read_calibration(partial(shared_manifold, make_net))
        model, status = fit(*floating[:2], "exact")
        models = {kind: fit(*sealed[:2], kind) for kind in STRESSES}
        for rule, (fitted, reason) in (*models.items(), ("floating-exact", (model, status))):
            if fitted is None:
                consistency.append((*key, rule, reason, "", ""))
                continue
            g0, base, derivative, h = fitted
            z = np.linalg.solve(h, np.ones(len(BANKS)))
            consistency.append((*key, rule, "ok", (g0-z.sum())/g0,
                                np.max(np.abs(base + z @ derivative))/g0))
        plans = {}
        for holdout, masks in SERVICE.items():
            layouts = {rule: old[key][rule] for rule in CONTROLS}
            for kind, (estimated, error) in models.items():
                if estimated is None:
                    profiles = None
                else:
                    profiles, error = predict(estimated, masks)
                layouts[kind] = (layouts[CONTROLS[0]] if profiles is None else
                                 choose(scores(profiles, sealed[-1]), len(masks), (SINGLE, DOUBLE)))
                setup.append((*key, holdout, kind, error or "ok", len(layouts[kind]),
                              max(sealed[0])/sealed[0][0]))
            plans[holdout] = layouts
        locked.append((*key, plans, {kind: item[0] for kind, item in models.items()}, model))
    (out / "outlet-response-lock.json").write_text(json.dumps(locked, separators=(",", ":")) + "\n")
    write_rows(out / "outlet-response-calibration.csv",
               "cohort family section holdout rule status meters max_pressure_ratio", setup)
    write_rows(out / "outlet-response-consistency.csv", "cohort family section rule status "
               "relative_total_flow max_absolute_inlet_flow", consistency)


def reduce_bills(service):
    by_section = defaultdict(float)
    for cohort, family, section, split, _, rule, _, _, cost in service:
        by_section[cohort, family, section, split, rule] += cost
    summary = []
    for family, split, rule in sorted({(f, s, k) for _, f, _, s, k in by_section}):
        same = [(key, cost) for key, cost in by_section.items() if key[1] == family and key[-2:] == (split, rule)]
        deltas = [cost - min(by_section[(*key[:-1], c)] for c in CONTROLS) for key, cost in same]
        summary.append((family, split, rule, sum(cost for _, cost in same),
                        sum(d < 0 for d in deltas), deltas.count(0), sum(d > 0 for d in deltas)))
    return summary


def accuracy_row(key, split, rule, profiles, p, q):
    predicted_p, predicted_q = map(np.array, zip(*profiles, strict=True))
    return (*key, split, rule, np.max(np.abs(predicted_p/p - 1)), np.max(np.abs(predicted_q-q)))


def evaluate(archive, out):
    locked = json.loads((out / "outlet-response-lock.json").read_text())
    truth, service, accuracy = [], [], []
    for data, frozen in zip(sections(archive), locked, strict=True):
        cohort, family, section, make_net = data
        key = cohort, family, section
        assert list(key) == frozen[:3]
        plans, models, floating_model = frozen[3:]
        for split, masks in SERVICE.items():
            schedule = tuple(map(banks_open, masks))
            p, q, r, ref, labels, caps = reference_panel(make_net, schedule)
            ps_float, qs_float = map(np.array, zip(*(flow(shared_manifold(make_net, b)) for b in schedule), strict=True))
            if floating_model is not None:
                profiles, status = predict(floating_model, masks)
                if not status:
                    accuracy.append(accuracy_row(key, split, "floating-exact", profiles, ps_float, qs_float))
            for rule, model in models.items():
                if model is None:
                    continue
                profiles, status = predict(model, masks)
                if status:
                    continue
                accuracy.append(accuracy_row(key, split, rule, profiles, p, q))
            layouts = {rule: tuple(map(tuple, layout)) for rule, layout in plans[split].items()}
            layouts["nominal-oracle"] = choose(scores(zip(p, q, strict=True), r[0]), len(schedule),
                                               (SINGLE, DOUBLE))
            for i, opened in enumerate(schedule):
                tags = (*key, split, "-".join(map(str, opened)))
                truth.extend((*tags, j, *ref[i, j], caps[i], labels[i, j]) for j in range(M-1))
                graded = {layout: grade(layout, p[i], q[i], labels[i], r[i])
                          for layout in sorted(set(layouts.values()))}
                for rule, layout in layouts.items():
                    n, witnessed = graded[layout]
                    assert n == witnessed
                    service.append((*tags, rule, len(layout), n, len(layout) + 1.5*(M-1-n)))
    write_rows(out / "outlet-response-accuracy.csv", "cohort family section holdout rule max_relative_pressure "
               "max_absolute_inlet_flow", accuracy)
    write_rows(out / "outlet-response-pressure.csv",
               "cohort family section holdout banks target pressure_head pressure_flow cap label", truth)
    write_rows(out / "outlet-response-service.csv",
               "cohort family section holdout banks rule meters decisions online_cost", service)
    write_rows(out / "outlet-response-cost.csv",
               "family holdout rule online_cost better tied worse", reduce_bills(service))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "grade"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    {"lock": lock, "grade": evaluate}[args.mode](args.archive, args.output)
