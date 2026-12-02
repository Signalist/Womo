"""Pressure screening after one selected footprint or one catalogue maximum."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from itertools import product
from math import ceil, floor, gcd
from time import process_time

import numpy as np
from scipy.optimize import linprog

from compromise import partition
from compromise_verify import WEIGHT
from fixed_geometry import MASK, nominal_field
from heldout_pressure_acceptance import CAPS, GUARD, HERE, M, Q, bounds, certify, incidence, records
from local import COLS
from pair_transfer import Independent, N, Plenum
from pleasant_pressure_selection import materials, table
from pressure_gap import read
from read_one import state
from taper import TOP

OUT = HERE / "pressure-summary.csv"
RANKS = HERE / "pressure-summary-ranks.csv"
HIT_MASKS = MASK < 1
HITS, GROUPS = incidence(tuple(COLS))
STARTS = np.cumsum([0, *map(len, COLS)])
SLICES = tuple(slice(lo, hi) for lo, hi in zip(STARTS, STARTS[1:]))
TOTAL_LPS = 0


def lp(*args, **kwargs):
    global TOTAL_LPS
    TOTAL_LPS += 1
    result = linprog(*args, **kwargs, method="highs")
    assert result.success, result.message
    return result


def group_extreme(weights, masses):
    return sum(mass * max(weights[sl]) for mass, sl in zip(masses, SLICES, strict=True))


class Footprint:
    def __init__(self, row, mask, report):
        self.masses = row["mass"]
        self.query = HITS[mask]
        self.rounding = row["rounding_l1"]+GUARD
        self.background = np.asarray(row["background"], dtype=np.int64)
        self.parts = tuple((np.flatnonzero(self.query[sl] == 0) + sl.start,
                            np.flatnonzero(self.query[sl] == 1) + sl.start) for sl in SLICES)
        mandatory = sum(m for m, (outside, _) in zip(self.masses, self.parts, strict=True) if not len(outside))
        available = sum(m for m, (outside, inside) in zip(self.masses, self.parts, strict=True)
                        if len(outside) and len(inside))
        self.lo = max(0, floor(Q*(report-self.rounding))-int(self.background[mask])-mandatory)
        self.hi = min(available, ceil(Q*(report+self.rounding))-int(self.background[mask])-mandatory)
        assert self.lo <= self.hi
        self.query_matrix = np.vstack((self.query, -self.query))
        self.query_rhs = np.asarray((self.hi+mandatory, -self.lo-mandatory))/Q

    def extreme(self, weights):
        """Exact greedy maximum with one total across all hit subsets."""
        best = 0
        choices = []
        for mass, (outside, inside) in zip(self.masses, self.parts, strict=True):
            if not len(outside) or not len(inside):
                best += mass * max(int(weights[i]) for i in (inside if len(inside) else outside))
                continue
            out = max(int(weights[i]) for i in outside)
            inn = max(int(weights[i]) for i in inside)
            choices.append((inn-out, mass))
            best += mass*out
        remaining = min(self.hi, max(self.lo, sum(mass for slope, mass in choices if slope > 0)))
        for slope, capacity in sorted(choices, reverse=True):
            consumed = min(remaining, capacity)
            best += slope*consumed
            remaining -= consumed
        assert remaining == 0
        return best

    def extrema(self):
        mass = np.asarray(self.masses)/Q
        low, high = [], []
        for row in HITS:
            a, b = -self.extreme(-row), self.extreme(row)
            for sign, limit in ((1, a), (-1, b)):
                result = lp(sign*row, A_ub=self.query_matrix, b_ub=self.query_rhs,
                            A_eq=GROUPS, b_eq=mass, bounds=(0, None))
                assert abs(sign*result.fun-limit/Q) < 1e-7
            low.append(a)
            high.append(b)
        lower = 1/(1-np.maximum(0, (self.background+np.asarray(low))/Q-self.rounding)/2)-GUARD
        upper = 1+(self.background+np.asarray(high))/Q+self.rounding
        return lower, upper

    def peak_dual(self):
        matrix = np.column_stack((HITS, -np.ones(M)))
        query = np.column_stack((self.query_matrix, np.zeros(2)))
        result = lp(np.r_[np.zeros(HITS.shape[1]), 1.],
                    A_ub=np.vstack((matrix, query)), b_ub=np.r_[-self.background/Q, self.query_rhs],
                    A_eq=np.column_stack((GROUPS, np.zeros(len(self.masses)))),
                    b_eq=np.asarray(self.masses)/Q, bounds=(0, None))
        weights = np.asarray(partition(-result.ineqlin.marginals[:M], WEIGHT), dtype=np.int64)
        value = (int(weights@self.background)-self.extreme(-(weights@HITS)))/(Q*WEIGHT)
        assert value <= result.fun+1e-7
        return 1/(1-max(0, value-self.rounding)/2)-GUARD


def integer_rank(vectors):
    """Eliminate over the rationals with integer rows."""
    pivots = {}
    for vector in vectors:
        row = list(map(int, vector))
        for j in range(len(row)):
            value = row[j]
            if not value:
                continue
            if j not in pivots:
                common = gcd(*row[j:])
                pivots[j] = [v//common for v in row]
                break
            base = pivots[j]
            row = [base[j]*x-value*y for x, y in zip(row, base, strict=True)]
            common = gcd(*row[j+1:])
            if common:
                row = [x//common for x in row]
    return len(pivots)


def distinct_masks(masses, background):
    order = {}
    for i, row in enumerate(HITS):
        projected = []
        offset = int(background[i])
        for mass, sl in zip(masses, SLICES, strict=True):
            if mass:
                block = row[sl]
                offset += mass*int(block[-1])
                projected.extend(map(int, block[:-1] - block[-1]))
        order.setdefault((offset, tuple(projected)), i)
    return {i: vector for (_, vector), i in order.items()}


def rounded_hits(allocation, masses, background):
    projected = []
    for mass, sl in zip(masses, SLICES, strict=True):
        proportions = np.maximum(0, allocation[sl])
        if mass:
            projected.extend(partition(proportions, mass))
        else:
            projected.extend([0]*len(proportions))
    return HITS@np.asarray(projected, dtype=np.int64)+background


def feasible_gap(candidate, alternatives, result, masses, background):
    evaluated = rounded_hits(result.x, masses, background)
    return int(evaluated[candidate]-max(evaluated[alternatives]))


def dominance_gap(candidate, alternatives, weights, masses, background):
    normal = sum(weights)
    assert min(weights) >= 0 and normal > 0
    direction = [normal*int(a)-sum(w*int(b) for b, w in zip(column, weights, strict=True))
                 for a, column in zip(HITS[candidate], HITS[alternatives].T, strict=True)]
    offset = normal*int(background[candidate])-sum(w*int(background[j])
                                                  for j, w in zip(alternatives, weights, strict=True))
    return offset+group_extreme(direction, masses)


def exact_domination(candidate, alternatives, result, masses, background):
    weights = np.maximum(0, -result.ineqlin.marginals)
    assert abs(weights.sum()-1) < 1e-7
    for total in (WEIGHT, WEIGHT*64):
        if dominance_gap(candidate, alternatives, partition(weights, total), masses, background) <= 0:
            return True
    for denominator in (64, 4096):
        rational = [Fraction(float(w)).limit_denominator(denominator) for w in weights]
        if dominance_gap(candidate, alternatives, rational, masses, background) <= 0:
            return True
    return False


def winner_witnesses(row, distinct):
    masses = row["mass"]
    background = np.asarray(row["background"], dtype=np.int64)
    eq = np.column_stack((GROUPS, np.zeros(len(masses))))
    witnesses = {}
    unresolved = []
    for i in distinct:
        other = [j for j in distinct if j != i]
        result = lp(np.r_[np.zeros(HITS.shape[1]), -1.],
                    A_ub=np.column_stack((HITS[other]-HITS[i], np.ones(len(other)))),
                    b_ub=(background[i]-background[other])/Q,
                    A_eq=eq, b_eq=np.asarray(masses)/Q, bounds=[(0, None)]*HITS.shape[1]+[(None, None)])
        gap = feasible_gap(i, other, result, masses, background)
        assert gap/Q <= -result.fun+1e-7
        if gap > 0:
            witnesses[i] = gap
        elif not exact_domination(i, other, result, masses, background):
            unresolved.append(i)
    return witnesses, unresolved


def rank_bounds(row):
    distinct = distinct_masks(row["mass"], row["background"])
    if len(distinct) == 1:
        return dict(classes=1, essential=1, unknown=0, rank_lo=0, rank_hi=0,
                    rank_gap_0001=0, rank_gap_001=0)
    witnesses, unresolved = winner_witnesses(row, distinct)
    selected = dict(rank_lo=list(witnesses), rank_hi=[*witnesses, *unresolved],
                    rank_gap_0001=[i for i, gap in witnesses.items() if gap*10000 > Q],
                    rank_gap_001=[i for i, gap in witnesses.items() if gap*1000 > Q])
    ranks = {}
    for key, ids in selected.items():
        rows = [distinct[i] for i in ids]
        ranks[key] = integer_rank(rows)
        if rows and rows[0]:
            assert ranks[key] == np.linalg.matrix_rank(rows)
    return dict(classes=len(distinct), essential=len(witnesses), unknown=len(unresolved), **ranks)


def asset_records():
    old = {r["sha256"]: r for r in read("heldout-pressure-truth.json.gz")}
    for source, _, _, digest, material, _ in records():
        block = old[digest]
        assert block["source"] == source
        yield source, digest, material, block
    pleasant = {r["sha256"]: r for r in read("pleasant-pressure-truth.json.gz")}
    for layer, y, x, digest, material in materials():
        block = pleasant[digest]
        assert (layer, y, x) == (block["layer"], block["y"], block["x"])
        yield "Pleasant Lake", digest, material, block


def baselines():
    output = {}
    for filename in ("heldout-pressure-acceptance.csv", "pleasant-pressure-selection.csv"):
        with (HERE/filename).open() as f:
            for row in csv.DictReader(f):
                if row.get("mode", "record") != "record" or float(row["cap"]) == 1.50:
                    continue
                key = row["sha256"], float(row["cap"])
                output.setdefault(key[0], {})[key[1]] = row
    return output


def unresolved(lower, upper, cap):
    return lower <= cap < max(np.atleast_1d(upper))


def run():
    start = process_time()
    engines = Independent(N), Plenum()
    control = baselines()
    ranks, result = [], []
    for source, digest, material, truth in asset_records():
        (head, field), (flow, check) = (nominal_field(e, material) for e in engines)
        np.testing.assert_allclose((head, field.sum(), check.sum()), (flow, 1, 1), atol=0, rtol=1e-8)
        np.testing.assert_allclose(field, check, atol=1e-10, rtol=1e-6)
        row = state(field)
        hits = np.sum(HIT_MASKS*field, axis=(1, 2))
        hits_check = np.sum(HIT_MASKS*check, axis=(1, 2))
        np.testing.assert_allclose(hits, hits_check, atol=GUARD, rtol=0)
        coarse = bounds(row)
        target = int(np.argmax(coarse[1]))
        release = Footprint(row, target, hits[target])
        lower, upper = release.extrema()
        footprint = (max(coarse[0], max(lower), release.peak_dual()), np.minimum(coarse[1], upper))
        raw_truth, check_truth = np.asarray(truth["head"]), np.asarray(truth["flow"])
        assert np.all(footprint[1] >= np.maximum(raw_truth, check_truth)-GUARD)
        assert footprint[0] <= min(raw_truth.max(), check_truth.max())+GUARD
        hit_max = max(hits)
        maximum = (1/(1-hit_max/2)-GUARD, 1+hit_max+GUARD)
        check_max = max(hits_check)
        check_screen = (1/(1-check_max/2)-GUARD, 1+check_max+GUARD)
        assert maximum[0] <= min(raw_truth.max(), check_truth.max())+GUARD
        assert maximum[1] >= max(raw_truth.max(), check_truth.max())-GUARD
        quantized = {}
        for bits in (8, 12, 16):
            levels = 2**bits-1
            scalar = round(levels*hit_max)/levels
            lo, hi = max(0, scalar-0.5/levels), min(1, scalar+0.5/levels)
            assert lo-1e-14 <= hit_max <= hi+1e-14
            quantized[bits] = (1/(1-lo/2)-GUARD, 1+hi+GUARD)
        ranks.append(dict(source=source, sha256=digest, **rank_bounds(row)))
        local_support = int((HIT_MASKS[target]&TOP).sum())
        for cap, base in control[digest].items():
            passed = raw_truth.max() <= cap
            _, checks = certify(*footprint, raw_truth, cap)
            assert passed == bool(int(base["truth_pass"])) == (check_truth.max()<=cap)
            assert certify(*coarse, raw_truth, cap)[1] == int(base["coarse_checks"])
            global_unresolved = unresolved(*maximum, cap)
            assert global_unresolved == unresolved(*check_screen, cap) == (int(base["full_checks"]) > 0)
            assert unresolved(*footprint, cap) == (checks > 0)
            finite = {}
            for bits, (lo, hi) in quantized.items():
                pending = unresolved(lo, hi, cap)
                assert pending or (not global_unresolved and (hi <= cap) == passed)
                finite[f"maximum_{bits}bit_unresolved"] = int(pending)
            result.append(dict(source=source, sha256=digest, cap=f"{cap:.5f}", truth_pass=int(passed),
                               mask=target, footprint_new_cells=local_support,
                               all_masks=M, all_new_cells=int(TOP.sum()),
                               coarse_checks=base["coarse_checks"], read29_checks=base["read29_checks"],
                               oracle_checks=base["oracle_checks"], footprint_checks=checks,
                               full_checks=base["full_checks"], maximum_unresolved=int(global_unresolved),
                               **finite))
        assert TOTAL_LPS <= 11000 and process_time()-start < 240
    assert len(ranks) == 95 and len(result) == 330 and len(ranks)*2 == 190
    return ranks, result


def verify_two_strength_disc():
    """Exact corner checks on a box enclosing the lower-bound disc."""
    F = Fraction
    for p1, p2 in product((F(49, 100), F(51, 100)), (F(9, 100), F(11, 100))):
        p = (p1, p2, 1-p1-p2)
        assert min(p) > 0 and 3*p2 < p1 < 9*p2
        masks = ((F(3, 4), F(1), F(1)), (F(1), F(1, 4), F(1)))
        direct = [1/sum(a*x for a, x in zip(mask, p, strict=True)) for mask in masks]
        trials = [sum(x/a for a, x in zip(mask, p, strict=True)) for mask in masks]
        assert max(direct) == 1/(1-p1/4)
        assert max(trials) == 1+3*p2
    # The same unweighted hit maximum can leave different acceptance bounds.
    first, second = (F(1, 2), F(9, 100)), (F(1, 2), F(11, 100))
    assert max(first) == max(second)
    cap = F(13, 10)
    assert 1/(1-first[0]/4) <= 1+3*first[1] < cap < 1+3*second[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = process_time()
    verify_two_strength_disc()
    ranks, result = run()
    for path, rows in ((RANKS, ranks), (OUT, result)):
        contents = table(rows)
        if args.verify:
            assert path.read_text() == contents
        else:
            path.write_text(contents)
    print("Exact rank distribution", Counter((r["rank_lo"], r["rank_hi"]) for r in ranks))
    print(TOTAL_LPS+95, "LPs including coarse peak,", f"{process_time()-start:.2f} CPU seconds.")


if __name__ == "__main__":
    main()
