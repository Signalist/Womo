"""Finite pressure margins for reflected layouts and a replay of unlinked logs."""

import argparse
import csv
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import csc_matrix, vstack

from cap_averaging import M, TRAIN, panels, pressure_cuts
from multilevel_layout import GUARD, Circuit, best_scores, verify_report_pair
from multilevel_marginals import constraints
from pair_exact import loss
from saigup_inlet import ROOT
from saigup_layout_transfer import flow, write_rows


ERROR = F(1, 400)
AMPLITUDE = F(1, 30)
RADII = (F(0), F(1, 400), F(1, 100), F(1, 50), F(1, 25), F(3, 50))
LEVELS = (2, 5, 7)
ARCHIVE_RADII = (.01, .05)


def pressure_caps(circuit, radius):
    extra = radius * (circuit.cap - 1)
    return circuit.cap - extra, circuit.cap + extra


def support_margin(circuit, levels, words):
    """Guaranteed fractional excess-cap margin across both signs and all half-splits."""
    scale = AMPLITUDE / (levels - 1)

    @cache
    def pressure(left, right):
        x, y = [circuit.x * (1 + scale * s / circuit.width) for s in (left, right)]
        return 1 / (1 - loss(x) - loss(y))

    margins = []
    for word in words:
        centered = tuple(2 * a - levels + 1 for a in word)
        total = sum(centered)
        if not total:
            margins.append(F(0))
            continue
        halves = {sum(group) for group in combinations(centered, circuit.width)}
        margin = min(
            ((pressure(sign * left, sign * (total - left)) - circuit.cap)
             * (1 if sign * total > 0 else -1)) / (circuit.cap - 1)
            for sign, left in product((-1, 1), halves)
        )
        margins.append(margin)
    return margins


def exact_basis(matrix, approximate):
    """Recover a rational basic feasible solution on the floating LP support."""
    active = np.flatnonzero(approximate > 1e-10)
    selected = matrix[:, active].tocsr()
    pivots = {}
    for i in range(selected.shape[0]):
        lo, hi = selected.indptr[i:i+2]
        row = {int(j): F(int(a)) for j, a in zip(
            selected.indices[lo:hi], selected.data[lo:hi], strict=True
        ) if a}
        rhs = F(int(i == selected.shape[0] - 1))
        while row:
            j = min(row)
            a = row[j]
            if j not in pivots:
                pivots[j] = {k: v/a for k, v in row.items() if k != j}, rhs/a
                break
            tail, constant = pivots[j]
            del row[j]
            rhs -= a * constant
            for k, v in tail.items():
                value = row.get(k, 0) - a * v
                if value:
                    row[k] = value
                else:
                    row.pop(k, None)
        else:
            assert not rhs
    assert len(pivots) == len(active)
    x = {}
    for j in reversed(range(len(active))):
        row, rhs = pivots[j]
        x[j] = rhs - sum(a * x[k] for k, a in row.items())
    result = [F(0)] * matrix.shape[1]
    for j, column in enumerate(active):
        result[column] = x[j]
    return result


def exact_lp(matrix, objective):
    rhs = np.zeros(matrix.shape[0])
    rhs[-1] = 1
    result = linprog(-objective, A_eq=matrix, b_eq=rhs, bounds=(0, None), method="highs")
    assert result.success, result.message
    def feasible(primal):
        if any(x < 0 for x in primal):
            return False
        products = defaultdict(F)
        for j, probability in enumerate(primal):
            if probability:
                lo, hi = matrix.indptr[j:j+2]
                for i, coefficient in zip(matrix.indices[lo:hi], matrix.data[lo:hi], strict=True):
                    products[i] += int(coefficient) * probability
        return {i: v for i, v in products.items() if v} == {len(rhs) - 1: 1}

    primal = [F(float(x)).limit_denominator(10**5) for x in result.x]
    if not feasible(primal):
        primal = exact_basis(matrix, result.x)
    assert feasible(primal)

    dual = [-F(float(x)).limit_denominator(10**8) for x in result.eqlin.marginals]
    correction = F(0)
    for j, required in enumerate(objective):
        lo, hi = matrix.indptr[j:j+2]
        actual = sum(int(a) * dual[i] for i, a in zip(
            matrix.indices[lo:hi], matrix.data[lo:hi], strict=True
        ))
        correction = max(correction, int(required) - actual)
    upper = dual[-1] + correction
    lower = sum(int(y) * p for y, p in zip(objective, primal, strict=True))
    assert lower <= upper and upper - lower < F(1, 10**8)
    return primal, lower, upper


def scalar_upper(circuit, radius):
    """Explicit affine moment bound, and the hard-margin fraction used in it."""
    lo, hi = pressure_caps(circuit, radius)
    drop = min(1 / lo - 1 / circuit.cap, 1 / circuit.cap - 1 / hi)
    u, v = [circuit.x * (1 + sign * AMPLITUDE) for sign in (-1, 1)]
    max_loss = max(circuit.cutoff - 2 * loss(u), 2 * loss(v) - circuit.cutoff)
    alpha = drop * (1 + u)**2 / (max_loss * (1 + v)**2)
    return (1 - alpha) / (1 + alpha), alpha


def audit_affine_moment(circuit, states, primal, levels):
    """Check the available moments for the fixed crossing in the actual witnesses."""
    def moments(word, sign):
        centered = tuple(2 * a - levels + 1 for a in word)
        scale = AMPLITUDE / (levels - 1)
        affine = [scale * s for s in centered]
        total = sum(affine)
        values = []
        for left in combinations(affine, circuit.width):
            s = sum(left)
            x, y = [circuit.x * (1 + sign * z / circuit.width) for z in (s, total - s)]
            values.append((loss(x) + loss(y) - circuit.cutoff) * (1 + x) * (1 + y))
        degree = (2 * circuit.width - 1) // 3
        return [
            sum(v**k for v in values) / comb(circuit.n, circuit.width)
            for k in range(1, degree + 1)
        ]

    degree = (2 * circuit.width - 1) // 3
    differences = [F(0)] * degree
    for word, probability in zip(states, primal, strict=True):
        if probability:
            for i, (a, b) in enumerate(zip(moments(word, 1), moments(word, -1), strict=True)):
                differences[i] += probability * (a - b)
    assert differences == [0] * degree


def physical_pair(circuit, levels, states, primal, radius):
    word = next(w for w, p in zip(states, primal, strict=True) if p and 2 * sum(w) > circuit.n * (levels - 1))
    centered = tuple(AMPLITUDE * F(2 * a - levels + 1, levels - 1) for a in word)
    q = tuple((1 + sign * centered[i] if sign else GUARD) / circuit.total_mass
              for i, sign in circuit.ports)
    layout = circuit.train_layout()
    j = layout[0][-1]
    lo, hi = pressure_caps(circuit, radius)
    before, after = verify_report_pair(q, layout, j, ERROR, lo, hi)
    return circuit.width, levels, str(radius), str(before), str(lo), str(circuit.cap), str(hi), str(after)


def finite(output):
    rows, witnesses, support_rows = [], [], []
    for width, levels in product((2, 3, 4), LEVELS):
        circuit = Circuit(width, 5, 1, ERROR)
        cap_excess = circuit.cap - 1
        assert (2 * width - 1) * AMPLITUDE < GUARD - 1
        assert 1 - circuit.factor * GUARD * circuit.budget * width / circuit.total_mass > F(7, 10)
        lower_cap, upper_cap = pressure_caps(circuit, RADII[-1])
        assert loss(GUARD * circuit.x) < 1 - 1/lower_cap
        assert 2 * loss(GUARD / circuit.total_mass) < 1 - 1/lower_cap
        assert loss(F(7, 10)) > 1 - 1/upper_cap
        guard_loss = 2 * loss(circuit.x * (GUARD + (circuit.n - 1) * (1 - AMPLITUDE)) / circuit.n)
        assert guard_loss > circuit.cutoff
        words, constraints_for_two, _ = constraints(circuit.n, levels)
        marginal = constraints_for_two[:-2, :len(words)]
        index = {w: i for i, w in enumerate(words)}
        reflected = [index[tuple(levels - 1 - j for j in reversed(w))] for w in words]
        matched = (marginal - marginal[:, reflected]).tocsc()
        margins = support_margin(circuit, levels, words)
        for radius in RADII:
            ids = [i for i, m in enumerate(margins) if m > radius]
            assert all(margins[i] == margins[reflected[i]] for i in range(len(words)))
            support = [words[i] for i in ids]
            matrix = vstack((matched[:, ids], csc_matrix(np.ones((1, len(ids))))), format="csc")
            objective = np.array([int(2 * sum(w) < circuit.n * (levels - 1)) for w in support])
            primal, p, dual = exact_lp(matrix, objective)
            gap = 2 * p - 1
            scalar, normalized = scalar_upper(circuit, radius)
            assert 0 <= gap <= scalar
            informed, mixed = best_scores(circuit, gap)
            assert informed - mixed == (circuit.budget - 1) * gap / 2
            audit_affine_moment(circuit, support, primal, levels)
            rows.append((width, levels, float(radius), len(support), str(gap), str(2 * dual - 1),
                         str(informed - mixed), float(scalar), float(normalized),
                         float(cap_excess * radius * 10**6)))
            support_rows.extend(
                (width, levels, float(radius), ".".join(map(str, w)), str(pw), str(margins[i]))
                for i, w, pw in zip(ids, support, primal, strict=True) if pw
            )
            if levels == 7 and radius in (F(1, 100), F(1, 25)):
                witnesses.append(physical_pair(circuit, levels, support, primal, radius))

    write_rows(output / "pressure-resolution-finite.csv",
               "width levels radius allowed_histograms gap gap_dual regret moment_upper normalized_radius pressure_ppm", rows)
    write_rows(output / "pressure-resolution-witnesses.csv",
               "width levels radius word probability margin", support_rows)
    write_rows(output / "pressure-resolution-pressure.csv",
               "width levels radius pass_pressure lower_cap cap upper_cap same_report_pressure", witnesses)


def assignment_bounds(pass_mask):
    rows, low = linear_sum_assignment(pass_mask)
    _, high = linear_sum_assignment(pass_mask, maximize=True)
    return int(pass_mask[rows, low].sum()), int(pass_mask[rows, high].sum())


def band_audit(sums, headroom, radius):
    lo, hi = headroom * (1 - radius), headroom * (1 + radius)
    band = (sums >= lo) & (sums <= hi)
    _, maximum_band = assignment_bounds(band)
    center = assignment_bounds(sums < headroom)
    lower, upper = [assignment_bounds(sums < x) for x in (lo, hi)]
    span = max(a[1] - a[0] for a in (center, lower, upper))
    for breakpoint in np.unique(sums[band & (sums < hi)]):
        l, u = assignment_bounds(sums <= breakpoint)
        span = max(span, u - l)
    aligned_band = int(band.diagonal().sum())
    assert aligned_band <= maximum_band
    if not maximum_band:
        assert center == lower == upper and span == center[1] - center[0]
    return aligned_band, maximum_band, center, lower, upper, span


def replay(archive, output):
    with (ROOT / "cap-averaging-intervals.csv").open() as stream:
        archived = {
            (r["cohort"], r["family"], r["section"], int(r["boundary"])):
            tuple(float(r[k]) for k in ("exact_lo", "exact_hi", "true_score"))
            for r in csv.DictReader(stream) if r["setting"] == "point2" and float(r["error"]) == float(ERROR)
        }
    rows = []
    for cohort, family, section, make_net in panels(archive):
        ratio, profiles = map(np.array, zip(*(flow(make_net(b)) for b in TRAIN), strict=True))
        ratio /= make_net(TRAIN[0])[-1]
        upper = M**2 * np.minimum(1., float((1 + ERROR) / (1 - ERROR)) *
                                  (profiles[:, :-1] + profiles[:, 1:]))**2
        _, guard = pressure_cuts(np.zeros(len(TRAIN)), np.zeros(len(TRAIN)), ratio)
        for i in range(2, M - 1):
            sums = upper[:, i-2, None] + (upper[:, i] + guard)[None, :]
            key = cohort, family, section, i
            for radius in ARCHIVE_RADII:
                aligned, maximum, center, lower, high, span = band_audit(sums, 2., radius)
                old_center = np.array((*center, (sums.diagonal() < 2.).sum())) / len(TRAIN)
                np.testing.assert_allclose(old_center, archived[key], atol=5e-14, rtol=0.)
                rows.append((*key, radius, aligned, maximum, *center, *lower, *high, span))
            del archived[key]
    assert not archived and len(rows) == 1932
    write_rows(output / "pressure-resolution-replay.csv",
               "cohort family section boundary radius aligned_band maximum_band center_lo center_hi "
               "lower_lo lower_hi upper_lo upper_hi worst_width", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("finite", "replay"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.mode == "finite":
        finite(args.output)
    elif args.archive is None:
        parser.error("replay requires the SPE10 --archive path")
    else:
        replay(args.archive, args.output)
