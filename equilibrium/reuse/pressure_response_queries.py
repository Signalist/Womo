"""Selectively disclose nominal two-inlet response coefficients across strengths."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from cap_averaging import panels
from paired_record_queries import ERROR
from saigup_inlet import ROOT, fixed_flux, fixed_head
from saigup_layout_transfer import write_rows
from saigup_meter_error import PairEnvelope, bounds


MULTIPLIERS = np.array([1.25, 1.5, 2., 3.])
BETA = 1 - 1 / MULTIPLIERS
PATTERNS = ("center", "high", "low")
SIGNS = np.array([0, 1, -1])
SERVICE = tuple(sorted(
    combinations(range(8), 6),
    key=lambda b: sha256(
        ("pressure-response-queries-20261205:" + "".join(map(str, b))).encode()
    ).hexdigest()
)[:4])
RULES = ("energy", "diagonal", "selective", "full-table")
ENERGY_GUARD = 2e-9
RESPONSE_GUARD = 2e-10


def transfer(net):
    a, b, g, source, m, resistance = net
    assert np.all(a[:m] == source) and np.all(b[:m] < source)
    np.testing.assert_allclose(g[:m] * resistance, 1., rtol=0., atol=2e-15)
    begin = perf_counter()
    head, solver = fixed_flux(a, b, g, source)
    duration_nominal = perf_counter() - begin
    drop = np.zeros((source + 1, m))
    drop[a[:m], np.arange(m)] = 1.
    drop[b[:m], np.arange(m)] = -1.
    begin = perf_counter()
    # Select the source and inlet values of the conducted dipoles directly.
    conducted = solver.solve(drop)
    columns = (conducted[a[:m], :] - conducted[b[:m], :]) / resistance
    duration_table = perf_counter() - begin
    np.testing.assert_allclose(columns, columns.T, atol=2e-9, rtol=0.)
    t = (columns + columns.T) / 2
    spectrum = np.linalg.eigvalsh(t)
    assert spectrum.min() >= -2e-9 and spectrum.max() <= 1 + 2e-9 and t.min() >= -2e-9
    q = (head[source] - head[b[:m]]) / resistance
    assert q.min() > 0 and abs(q.sum() - 1.) < 1e-7
    diagonal = np.clip(t.diagonal(), 0., 1.)
    coupling = np.maximum(0., t.diagonal(1))
    return head[source], q, diagonal, coupling, (duration_nominal, duration_table)


def response_coefficients(diagonal, coupling):
    """The entries of beta times the projected two-inlet resolvent."""
    beta = BETA[:, None]
    u = 1 - beta * diagonal[:-1]
    v = 1 - beta * diagonal[1:]
    w = beta * coupling
    det = u*v - w*w
    assert np.all(det > 0.)
    return beta * v / det, beta * w / det, beta * u / det


def evaluate_form(a, c, d, x, s):
    y = s - x
    return a*x*x + 2*c*x*y + d*y*y


def quadratic_interval(projection, coefficients):
    """Exact extrema for a positive, nonnegative-entry quadratic over the polygon."""
    lx, ly, ux, uy, s0, s1 = [x[:, None, :] for x in projection]
    a, c, d = coefficients
    curvature = a + d - 2*c
    assert np.all(curvature > 0.)
    low_x = np.clip((d-c)*s0 / curvature, np.maximum(lx, s0-uy), np.minimum(ux, s0-ly))
    left = np.maximum(lx, s1-uy)
    right = np.minimum(ux, s1-ly)
    assert np.all(left <= right + 1e-10)
    return (
        evaluate_form(a, c, d, low_x, s0),
        np.maximum(evaluate_form(a, c, d, left, s1), evaluate_form(a, c, d, right, s1)),
    )


def threshold(low, high, p, cap):
    return np.where(high < cap - ENERGY_GUARD * p, 1, np.where(low > cap + ENERGY_GUARD * p, -1, 0))


def energy_bounds(energy, p, resistance):
    elo, ehi = [x[:, None, :] for x in energy]
    return (
        p / (1 - BETA[:, None] * resistance * elo / p),
        p + (MULTIPLIERS[:, None] - 1) * resistance * ehi,
    )


def intersect(first, second):
    lo = np.maximum(first[0], second[0])
    hi = np.minimum(first[1], second[1])
    assert np.all(lo <= hi + 1e-8*np.maximum(hi, 1e-30))
    return lo, hi


def issue(layout, p, q, resistance, diagonal, actual_coupling):
    envelope = PairEnvelope(len(q), layout)
    z = np.array([q[list(group)].sum() for group in layout])
    reported = (1 + ERROR * SIGNS[:, None]) * z
    reports = bounds(reported, ERROR, "relative", False)
    projection = envelope.projection(*reports)
    energies = envelope.energy(*reports)
    base = energy_bounds(energies, p, resistance)
    cap = p + 2 * resistance / len(q)**2
    a, d = diagonal[:-1], diagonal[1:]
    ceiling = np.sqrt(np.minimum(a*d, (1-a)*(1-d))) + RESPONSE_GUARD
    assert np.all(actual_coupling <= ceiling)
    left, right = [
        quadratic_interval(projection, response_coefficients(diagonal, c))
        for c in (np.zeros_like(ceiling), ceiling)
    ]

    def pressure(raw):
        return p + resistance*raw[0], p + resistance*raw[1]

    at_zero = threshold(*intersect(base, pressure(left)), p, cap)
    at_max = threshold(*intersect(base, pressure(right)), p, cap)
    diagonal_only = threshold(*intersect(base, pressure((left[0], right[1]))), p, cap)
    assert np.array_equal(diagonal_only, np.where(at_zero == at_max, at_zero, 0))
    ask = np.any(at_zero != at_max, axis=1)
    started = perf_counter()
    coefficients = response_coefficients(diagonal, actual_coupling)
    x, y = q[:-1], q[1:]
    predicted = p + resistance * evaluate_form(*coefficients, x, x+y)
    direct_seconds = perf_counter() - started
    full = threshold(*intersect(base, pressure(quadratic_interval(projection, coefficients))), p, cap)
    selected = np.where(ask[:, None, :], full, diagonal_only)
    assert np.array_equal(selected, full)
    return (threshold(*base, p, cap), diagonal_only, selected, full), ask, predicted, direct_seconds


def brute_extrema(polygon, coeff):
    lx, ly, ux, uy, s0, s1 = polygon
    rows = np.array([[1.,0.], [0.,1.], [1.,0.], [0.,1.], [1.,1.], [1.,1.]])
    ends = np.array([lx, ly, ux, uy, s0, s1])
    vertices = []
    for i, j in combinations(range(6), 2):
        mat = rows[[i, j]]
        if abs(np.linalg.det(mat)) < 0.5:
            continue
        x, y = np.linalg.solve(mat, ends[[i, j]])
        if lx-1e-12 <= x <= ux+1e-12 and ly-1e-12 <= y <= uy+1e-12 and s0-1e-12 <= x+y <= s1+1e-12:
            vertices.append(np.array([x, y]))
    assert vertices
    a, c, d = coeff
    matrix = np.array([[a, c], [c, d]])
    values = [v @ matrix @ v for v in vertices]
    upper = max(values)
    for left, right in combinations(vertices, 2):
        edge = right-left
        denominator = edge @ matrix @ edge
        if denominator > 1e-25:
            u = np.clip(-(edge @ matrix @ left)/denominator, 0., 1.)
            point = left + u*edge
            values.append(point @ matrix @ point)
    return min(values), upper


def verify_polygon():
    rng = np.random.default_rng(20261205)
    checks = 0
    for k in range(12):
        q = rng.uniform(.1, 1., 8)
        q /= q.sum()
        layout = ((0,), (2, 3), (4, 5)) if k % 2 else ((0, 1), (3,), (6, 7))
        shape = np.sort(rng.uniform(.02, .5, 8))
        coupling = rng.uniform(.0, .8, 7) * np.sqrt(shape[:-1]*shape[1:])
        coeff = response_coefficients(shape, coupling)
        exact_masses = np.array([sum(q[list(group)]) for group in layout])
        projection = PairEnvelope(8, layout).projection(
            *bounds((1+ERROR*SIGNS[:,None])*exact_masses, ERROR, "relative", False)
        )
        lo, hi = quadratic_interval(projection, coeff)
        for w, s, j in np.ndindex(lo.shape):
            limits = [x[w, j] for x in projection]
            penalties = [x[s, j] for x in coeff]
            np.testing.assert_allclose(brute_extrema(limits, penalties), (lo[w,s,j],hi[w,s,j]),
                                       rtol=1e-10, atol=1e-12)
            checks += 1
    assert checks == 1008
    return checks


def lock(archive, output):
    check_count = verify_polygon()
    saved = json.loads((ROOT / "shared-logger-lock.json").read_text())
    locks, tables, periods, bills = [], [], [], []
    for source, old in zip(panels(archive), saved, strict=True):
        cohort, family, section, make_net = source
        key = cohort, family, section
        assert old[:3] == list(key)
        layout = tuple(map(tuple, old[-1]["sort-no-link"][1]))
        for banks in SERVICE:
            tag = "".join(map(str, banks))
            net = make_net(banks)
            resistance = net[-1]
            p, q, diagonal, coupling, times = transfer(net)
            outcomes, ask, predicted, direct = issue(layout,p,q,resistance,diagonal,coupling)
            locks.append((*key, tag, float(p), float(resistance), predicted.tolist(),
                          [it.tolist() for it in outcomes], ask.tolist()))
            for j, (fraction, self_response) in enumerate(zip(q, diagonal, strict=True)):
                tables.append((*key, tag, j, fraction, self_response, coupling[j] if j < len(coupling) else ""))
            periods.append((*key, tag, len(q), *times, direct))
            for index, pattern in enumerate(PATTERNS):
                for rule, decisions in zip(RULES, outcomes, strict=True):
                    diagonal_entries = 0 if rule == "energy" else len(q)
                    cross_entries = (
                        len(q)-1 if rule == "full-table" else int(ask[index].sum()) if rule == "selective" else 0
                    )
                    statuses = decisions[index]
                    for k, multiplier in enumerate(MULTIPLIERS):
                        bills.append((*key, tag, pattern, rule, multiplier, len(layout), diagonal_entries,
                                      cross_entries, int(np.count_nonzero(statuses[k] == 1)),
                                      int(np.count_nonzero(statuses[k] == -1)),
                                      int(np.count_nonzero(statuses[k] == 0))))
    (output / "pressure-response-queries-lock.json").write_text(json.dumps(locks,separators=(",",":"))+"\n")
    write_rows(output / "pressure-response-queries-coefficients.csv",
               "cohort family section banks port nominal_flow diagonal adjacent_coupling", tables)
    write_rows(output / "pressure-response-queries-timing.csv",
               "cohort family section banks rhs nominal_s table_s direct_response_s", periods)
    write_rows(output / "pressure-response-queries-cases.csv",
               "cohort family section banks pattern rule multiplier flow_reports diagonal_entries "
               "shared_coupling_entries passed rejected unresolved", bills)
    write_rows(output / "pressure-response-queries-polygon.csv", "independent_polygon_checks", [(check_count,)])


def reference(archive, output):
    locks = iter(json.loads((output / "pressure-response-queries-lock.json").read_text()))
    rows = []
    for cohort, family, section, make_net in panels(archive):
        for banks in SERVICE:
            co, fa, se, bits, nominal, resistance, predicted, verdicts, _ = next(locks)
            tag = "".join(map(str, banks))
            assert (co,fa,se,bits) == (cohort,family,section,tag)
            a,b,g,source,m,r = make_net(banks)
            assert resistance == r
            cap = nominal + 2 * r / m**2
            actual = np.empty((len(MULTIPLIERS), m - 1, 2))
            for k, multiplier in enumerate(MULTIPLIERS):
                for j in range(m-1):
                    changed = g.copy()
                    changed[j:j+2] /= multiplier
                    actual[k,j] = (
                        fixed_head(a,b,changed,source),
                        fixed_flux(a,b,changed,source)[0][source],
                    )
            np.testing.assert_allclose(actual[:,:,0], actual[:,:,1], rtol=2e-8, atol=0.)
            np.testing.assert_allclose(actual[:,:,0], predicted, rtol=2e-8, atol=0.)
            raw = np.where(actual < cap, 1, -1)
            minimum, maximum = actual.min(axis=-1), actual.max(axis=-1)
            truth = threshold(minimum, maximum, nominal, cap)
            disagree = raw[:, :, 0] != raw[:, :, 1]
            assert not np.any(disagree & (truth != 0))
            appointed = np.asarray(verdicts)
            assert np.all((appointed == 0) | (appointed == truth))
            for k, multiplier in enumerate(MULTIPLIERS):
                for j, (head, flux) in enumerate(actual[k]):
                    rows.append((co,fa,se,tag,multiplier,j,head,flux,predicted[k][j],cap,
                                 *raw[k,j],truth[k,j]))
    assert next(locks, None) is None
    write_rows(output / "pressure-response-queries-reference.csv",
               "cohort family section banks multiplier target fixed_head fixed_flux response cap raw_head raw_flux truth", rows)


def summarize(output):
    totals = defaultdict(lambda: np.zeros(5, dtype=int))
    with (output / "pressure-response-queries-cases.csv").open() as stream:
        for row in csv.DictReader(stream):
            k = row["family"], row["pattern"], row["rule"]
            first = row["multiplier"] == str(MULTIPLIERS[0])
            flow_reads, diag, coupling, required = [
                int(row[field]) for field in ("flow_reports","diagonal_entries","shared_coupling_entries","unresolved")
            ]
            totals[k] += (int(first), flow_reads * first, diag * first, coupling * first, required)
    rows = []
    for key, (states, meters, diag, cross, fallbacks) in sorted(totals.items()):
        family, pattern, _ = key
        old = totals[family, pattern, "energy"][-1]
        for price in (.25, 1.):
            service = meters + cross * price + 1.5 * fallbacks
            extra = (meters + 1.5 * old) - service
            rows.append((*key, states, meters, diag, cross, fallbacks, price, service,
                         extra, extra/states))
    write_rows(output / "pressure-response-queries-cost.csv",
               "family pattern rule nominal_states flow_reports diagonal_entries coupling_entries fallbacks "
               "coupling_price cost_before_diagonal net_gain_before_diagonal net_gain_per_state", rows)


def transfer_nominees(output):
    """Reuse the released nominal table for the previously frozen layouts."""
    ranked = {
        tuple(key): details["comparisons"]["nominee"]
        for *key, details in json.loads((ROOT / "service-opportunity-lock.json").read_text())
    }
    for *key, alternative in json.loads((ROOT / "service-opportunity-refinement-lock.json").read_text()):
        if sum(alternative["upper2"]) < sum(ranked[tuple(key)]["upper2"]):
            ranked[tuple(key)] = alternative
    table = defaultdict(list)
    with (output / "pressure-response-queries-coefficients.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ("cohort", "family", "section", "banks"))
            assert len(table[key]) == int(row["port"])
            table[key].append((float(row["nominal_flow"]), float(row["diagonal"]),
                               float(row["adjacent_coupling"] or "nan")))
    records, decisions = [], []
    locked = json.loads((output / "pressure-response-queries-lock.json").read_text())
    for co, family, section, bank, p, r, _, baseline, _ in locked:
        key = co, family, section, bank
        q, diagonal, adjacent = np.array(table.pop(key)).T
        layout = tuple(map(tuple, ranked[key[:3]]["layout"]))
        alt, _, _, _ = issue(layout, p, q, r, diagonal, adjacent[:-1])
        modes = (0, 3)
        old_values = [np.asarray(baseline[i]) for i in modes]
        new_values = [alt[i] for i in modes]
        decisions.append((*key, [x.tolist() for x in new_values]))
        for index, pattern in enumerate(PATTERNS):
            for k, multiplier in enumerate(MULTIPLIERS):
                for i, old, new in zip(modes, old_values, new_values, strict=True):
                    records.append((*key, pattern, multiplier, RULES[i], len(layout),
                                    int(np.count_nonzero(old[index, k] == 0)),
                                    int(np.count_nonzero(new[index, k] == 0))))
    assert not table
    (output / "pressure-response-queries-transfer-lock.json").write_text(
        json.dumps(decisions, separators=(",", ":")) + "\n"
    )
    write_rows(output / "pressure-response-queries-transfer.csv",
               "cohort family section banks pattern multiplier rule nominee_meters "
               "reference_fallbacks nominee_fallbacks", records)


def audit_transfer(output):
    truth = defaultdict(list)
    with (output / "pressure-response-queries-reference.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ("cohort", "family", "section", "banks"))
            truth[key].append(int(row["truth"]))
    checks = []
    for *key, verdicts in json.loads((output / "pressure-response-queries-transfer-lock.json").read_text()):
        actual = np.array(truth.pop(tuple(key))).reshape((len(MULTIPLIERS), -1))
        masks = np.array(verdicts)
        assert np.all((masks == 0) | (masks == actual))
        checks.append((*key, int(np.count_nonzero(masks)), actual.size))
    assert not truth
    write_rows(output / "pressure-response-queries-transfer-audit.csv",
               "cohort family section banks checked_certificates paired_reference_pressures", checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("lock","reference","summarize","transfer","transfer-audit"))
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--output", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.mode in ("summarize", "transfer", "transfer-audit"):
        {"summarize": summarize, "transfer": transfer_nominees,
         "transfer-audit": audit_transfer}[args.mode](args.output)
    elif args.archive is None:
        cli.error("lock and reference require --archive")
    else:
        {"lock":lock, "reference":reference}[args.mode](args.archive,args.output)
