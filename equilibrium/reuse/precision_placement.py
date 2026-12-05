"""Lock and grade one-pilot layouts with declared total-flow precision."""

import argparse
from collections import defaultdict
from functools import partial
from itertools import product
import json
from pathlib import Path

import numpy as np

from aquifer_commission import plates
from conservation_placement import cost_twice, mass_proposals, projected, select_layout
from saigup_inlet import ROOT, fixed_flux, fixed_head
from saigup_layout_transfer import PRIMARY, LocalScore, flow, write_rows
from saigup_meter_error import bounds
from spe10_commission import M, TEST, TRAIN, SINGLE, DOUBLE, assemble_plate, choose, fields, network, table
from total_flow_envelope import TotalFlowEnvelope, pressure_verdict
from total_flow_uncertainty import readings


LAYERS = (4, 14, 22, 32, 44, 54, 64, 72, 78, 84)
PILOTS = ((0, 1, 2), (2, 3, 4), (4, 5, 6), (0, 6, 7))
TOLERANCES = (0.005, 0.01, 0.025)
RULES = ("exact-total", "precision-local", "precision-conservation")
SIGNS = tuple(product((0, -1, 1), repeat=2))
assert set(PILOTS) <= set(TRAIN)


def windows(archive):
    raw = fields(archive)
    for index, layer in enumerate(LAYERS):
        yield "SPE10", str(layer), partial(network, raw, (layer, 200, 8 + 20 * (index % 2)))
    for family, section, gx, gy in plates(origin_divisor=1):
        yield family, section, partial(assemble_plate, gx, gy)


def global_verdict(envelope, group_bounds, total_bounds, p, r, cap):
    energies = envelope.ratios(*group_bounds, *total_bounds)
    return pressure_verdict(energies, p[:, None], r[:, None], cap[:, None])


def lock(archive, out):
    records = []
    for family, name, make_net in windows(archive):
        options = []
        for banks in PILOTS:
            net = make_net(banks)
            p, q = flow(net)
            r = net[-1]
            nominal = LocalScore(q, p / r, PRIMARY)
            original = choose(table(nominal, range(M - 1)), 1, (SINGLE, DOUBLE))
            pool = {original, (), *mass_proposals(nominal)}
            pressure, shares, resistance = np.array([p]), q[None, :], np.array([r])
            cap = pressure + 2 * resistance / M**2
            exact = select_layout({
                g: cost_twice(g, projected(g, pressure, shares, resistance)[0]) for g in pool
            })
            selections = []
            for tolerance in TOLERANCES:
                factor = (1 + tolerance) / (1 - tolerance)
                local = LocalScore(q, p / r, PRIMARY)
                local.pass_energy /= factor
                local.reject_energy *= factor
                local_layout = choose(table(local, range(M - 1)), 1, (SINGLE, DOUBLE))
                costs = {}
                for layout in pool | {local_layout}:
                    values = readings(shares, layout)
                    verdict = global_verdict(
                        TotalFlowEnvelope(M, layout), bounds(values, PRIMARY, "relative", True),
                        (1 / factor, factor), pressure, resistance, cap,
                    )
                    costs[layout] = cost_twice(layout, verdict)
                selections.append((exact, local_layout, select_layout(costs)))
            options.append((banks, selections))
        records.append((family, name, options))
    (out / "precision-placement-lock.json").write_text(json.dumps(records, separators=(",", ":")) + "\n")


def reference_panel(make_net, schedule=TEST):
    nominal, shares, resistance, references, labels, caps = [], [], [], [], [], []
    for banks in schedule:
        net = make_net(banks)
        a, b, g, src, m, r = net
        p, q = flow(net)
        h0 = fixed_head(a, b, g, src)
        cap = h0 + 2 * r / m**2
        np.testing.assert_allclose(p, h0, rtol=2e-8)
        exact = np.empty((m - 1, 2))
        for j in range(m - 1):
            changed = g.copy()
            changed[j:j+2] *= 0.5
            exact[j] = (fixed_head(a, b, changed, src), fixed_flux(a, b, changed, src)[0][src])
        np.testing.assert_allclose(exact[:, 0], exact[:, 1], rtol=2e-8)
        target_label = np.where(exact[:, 0] <= cap, 1, -1)
        assert np.array_equal(target_label, np.where(exact[:, 1] <= p + 2 * r / m**2, 1, -1))
        nominal.append(p)
        shares.append(q)
        resistance.append(r)
        references.append(exact)
        labels.append(target_label)
        caps.append(cap)
    return tuple(map(np.array, (nominal, shares, resistance, references, labels, caps)))


def grade_layout(layout, tolerance, p, q, r, caps, labels):
    values = readings(q, layout)
    envelope = TotalFlowEnvelope(M, layout)
    factor = (1 + tolerance) / (1 - tolerance)
    group_bounds = bounds(values, PRIMARY, "relative", True)
    lower, upper = envelope.ratios(*group_bounds, 1 / factor, factor)
    verdict = pressure_verdict((lower, upper), p[:, None], r[:, None], caps[:, None])
    assert np.all((verdict == 0) | (verdict == labels))

    # Closed form for an unread pair, and an achievable upper-energy floor
    # when any member is unread. Both follow by allocating the full residual.
    observed = np.zeros(M, dtype=bool)
    for group in layout:
        observed[list(group)] = True
    residual = (factor - group_bounds[0].sum(axis=1)) ** 2 / factor
    neither = ~observed[:-1] & ~observed[1:]
    at_least_one = ~observed[:-1] | ~observed[1:]
    np.testing.assert_allclose(upper[:, neither] - residual[:, None], 0, rtol=0, atol=3e-11)
    assert np.all(upper[:, at_least_one] >= residual[:, None] - 3e-11)

    witnessed = []
    for total_sign, branch_sign in SIGNS:
        total = 1 + total_sign * tolerance
        values_seen = values * (1 + branch_sign * PRIMARY)
        observed_verdict = global_verdict(
            envelope, bounds(values_seen, PRIMARY, "relative", False),
            (total / (1 + tolerance), total / (1 - tolerance)), p, r, caps,
        )
        assert np.all((observed_verdict == 0) | (observed_verdict == labels))
        witnessed.append(np.count_nonzero(observed_verdict, axis=1))
    worst = np.min(witnessed, axis=0)
    known = np.count_nonzero(verdict, axis=1)
    assert np.all(known <= worst)
    return verdict, worst


def grade(archive, out):
    frozen = json.loads((out / "precision-placement-lock.json").read_text())
    pressures, cases, totals = [], [], defaultdict(lambda: np.zeros(4, dtype=int))
    for (family, name, make_net), record in zip(windows(archive), frozen, strict=True):
        assert [family, name] == record[:2]
        p, q, r, references, labels, caps = reference_panel(make_net)
        for i, banks in enumerate(TEST):
            for j in range(M-1):
                pressures.append((family, name, *banks, j, *references[i, j], caps[i], labels[i, j]))
        cache = {}
        for (banks, choices), expected_banks in zip(record[2], PILOTS, strict=True):
            assert banks == list(expected_banks)
            for tolerance, layouts in zip(TOLERANCES, choices, strict=True):
                for rule, groups in zip(RULES, layouts, strict=True):
                    layout = tuple(map(tuple, groups))
                    key = tolerance, layout
                    if key not in cache:
                        cache[key] = grade_layout(layout, tolerance, p, q, r, caps, labels)
                    verdict, worst = cache[key]
                    for i, test in enumerate(TEST):
                        row = verdict[i]
                        passes = np.count_nonzero(row == 1)
                        rejects = np.count_nonzero(row == -1)
                        undecided = sum(1 << int(j) for j in np.flatnonzero(row == 0))
                        lower = 2 * len(layout) + 3 * (M - 1 - worst[i])
                        upper = 2 * len(layout) + 3 * (M - 1 - passes - rejects)
                        cases.append((family, name, *banks, *test, tolerance, rule, len(layout),
                                      passes, rejects, undecided, lower / 2, upper / 2))
                        totals[family, tolerance, rule] += [lower, upper, passes, rejects]
    write_rows(out / "precision-placement-pressure.csv",
               "family section bank1 bank2 bank3 target pressure_head pressure_flow cap label", pressures)
    write_rows(out / "precision-placement-settings.csv",
               "family section pilot1 pilot2 pilot3 bank1 bank2 bank3 tolerance rule meters "
               "pass reject undecided_bitmask online_cost_lower online_cost_upper", cases)
    family_size = {f: len({row[1] for row in frozen if row[0] == f}) for f in {row[0] for row in frozen}}
    summary = []
    for (family, tolerance, rule), (lower, upper, passes, rejects) in totals.items():
        n_pilots = len(PILOTS)
        setup = 25 * family_size[family]
        summary.append((family, tolerance, rule, family_size[family], setup, setup + lower / (2 * n_pilots),
                        setup + upper / (2 * n_pilots), passes / n_pilots, rejects / n_pilots))
    write_rows(out / "precision-placement-summary.csv",
               "family tolerance rule sections setup first_cycle_cost_lower first_cycle_cost_upper "
               "mean_pass mean_reject", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "grade"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    (lock if args.mode == "lock" else grade)(args.archive, args.output)
