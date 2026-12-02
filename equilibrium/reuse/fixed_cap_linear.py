"""Certify the exact linear-read dimension of a cap known before the reads."""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
from time import process_time

import numpy as np

from compromise import partition
from compromise_verify import WEIGHT
from fixed_geometry import nominal_field
from pair_transfer import Independent, N
from pleasant_pressure_selection import table
from pressure_summary import (GROUPS, HERE, HITS, M, Q, RANKS, asset_records, baselines,
                              distinct_masks, group_extreme, integer_rank, lp, rounded_hits, winner_witnesses)
from read_one import state

OUT = HERE / "fixed-cap-linear.csv"


def peak_range(masses, background):
    """Outward minimum-peak bracket with an exact feasible upper witness."""
    caps = [int(b)+group_extreme(w.tolist(), masses) for w, b in zip(HITS, background, strict=True)]
    q = np.asarray(masses)/Q
    result = lp(np.r_[np.zeros(HITS.shape[1]), 1],
                A_ub=np.column_stack((HITS, -np.ones(M))), b_ub=-background/Q,
                A_eq=np.column_stack((GROUPS, np.zeros(len(masses)))), b_eq=q, bounds=(0, None))
    witness = [int(v) for v in rounded_hits(result.x, masses, background)]
    weights = np.asarray(partition(-result.ineqlin.marginals, WEIGHT), dtype=np.int64)
    lower = F(int(weights@background)-group_extreme((-(weights@HITS)).tolist(), masses), WEIGHT)
    assert lower <= max(witness) <= max(caps)
    assert lower/Q <= result.fun+1e-7
    return lower, witness, caps


def removal_witness(mask, other, scores, interior, threshold):
    """Blend the rounded LP point back into all of the other inequalities."""
    weight = max((F(scores[j]-threshold, scores[j]-interior[j])
                  for j in other if scores[j] > threshold), default=F(0))
    assert 0 <= weight < 1
    blended = (1-weight)*scores[mask]+weight*interior[mask]
    if blended <= threshold:
        return False
    assert all((1-weight)*scores[j]+weight*interior[j] <= threshold for j in other)
    return True


def excluded(mask, other, dual, masses, background, threshold):
    """Upper bound on the removed score using any nonnegative combination."""
    for denominator in (16, 128, 4096):
        weights = [F(max(0, -float(w))).limit_denominator(denominator) for w in dual]
        direction = [int(a)-sum(w*int(b) for b, w in zip(col, weights, strict=True))
                     for a, col in zip(HITS[mask], HITS[other].T, strict=True)]
        rhs = int(background[mask])+sum(w*(threshold-int(background[j]))
                                        for j, w in zip(other, weights, strict=True))
        if rhs+group_extreme(direction, masses) <= threshold:
            return True
    return False


def facets(threshold, masses, background, masks, limits):
    lower, inside, upper = limits
    if threshold < lower:
        return "empty", [], []
    if threshold >= max(upper):
        return "all", [], []
    if threshold <= max(inside):
        return "undecided dimension", [], list(masks)

    candidates = [j for j in masks if upper[j] > threshold]
    rhs = np.array([float(threshold-int(b))/Q for b in background])
    q = np.asarray(masses)/Q
    active, unknown = [], []
    for j in candidates:
        other = [k for k in candidates if j != k]
        if not other:
            # Its individual maximum exceeds the cap, and all other masks always pass.
            active.append(j)
            continue
        result = lp(-HITS[j], A_ub=HITS[other], b_ub=rhs[other], A_eq=GROUPS, b_eq=q,
                    bounds=(0, None))
        point = list(map(int, rounded_hits(result.x, masses, background)))
        if removal_witness(j, other, point, inside, threshold):
            active.append(j)
            continue
        if excluded(j, other, result.ineqlin.marginals, masses, background, threshold):
            continue
        # The compatible shares are continuous even though the public sums
        # are rounded. Refine a witness without changing those sums.
        scale = 2**16
        refined = rounded_hits(result.x, [scale*m for m in masses], scale*background)
        if removal_witness(j, other, [F(int(v), scale) for v in refined], inside, threshold):
            active.append(j)
        else:
            unknown.append(j)
    assert active or unknown
    return "proper", active, [*active, *unknown]


def winner_intervals(record, masks, background):
    witnesses, unresolved = winner_witnesses(record, masks)
    assert not unresolved
    q = np.asarray(record["mass"])/Q
    result = {}
    for j, slope in masks.items():
        if j not in witnesses or not any(slope):
            continue
        other = [k for k in masks if k != j]
        matrix = HITS[other]-HITS[j]
        rhs = (background[j]-background[other])/Q
        bounds = []
        for sign in (1, -1):
            solution = lp(sign*HITS[j], A_ub=matrix, b_ub=rhs, A_eq=GROUPS, b_eq=q,
                          bounds=(0, None))
            bounds.append(sign*solution.fun+background[j]/Q)
        assert bounds[0] < bounds[1]
        result[j] = bounds
    return result


def verify_interval_facets(threshold, intervals, exact):
    """Unrounded numerical cross-check using winner cells instead of removal."""
    tolerance = 2e-8
    position = float(threshold)/Q
    certain = {j for j, (lo, hi) in intervals.items() if lo+tolerance < position < hi-tolerance}
    possible = {j for j, (lo, hi) in intervals.items() if lo-tolerance < position < hi+tolerance}
    assert certain <= set(exact) <= possible
    return len(possible-certain)


def rank(ids, slopes):
    matrix = [slopes[j] for j in ids]
    exact = integer_rank(matrix)
    if matrix and matrix[0]:
        assert exact == np.linalg.matrix_rank(matrix)
    return exact


def replay():
    with RANKS.open() as f:
        prior = {r["sha256"]: (int(r["rank_lo"]), int(r["rank_hi"])) for r in csv.DictReader(f)}
    lookup = baselines()
    fields = Independent(N)
    rows = []
    for source, digest, material, _ in asset_records():
        _, field = nominal_field(fields, material)
        record = state(field)
        masses = record["mass"]
        background = np.asarray(record["background"], dtype=np.int64)
        masks = distinct_masks(masses, background)
        limits = peak_range(masses, background)
        intervals = winner_intervals(record, masks, background)
        old_lo, old_hi = prior[digest]
        for cap in lookup[digest]:
            exact = F(f"{cap:.5f}")
            accept = Q*(exact-1)
            fail = Q*2*(1-1/exact)
            left = facets(accept, masses, background, masks, limits)
            right = facets(fail, masses, background, masks, limits)
            borderline = verify_interval_facets(accept, intervals, left[1])
            borderline += verify_interval_facets(fail, intervals, right[1])
            accept_lo, accept_hi = rank(left[1], masks), rank(left[2], masks)
            reject_lo, reject_hi = rank(right[1], masks), rank(right[2], masks)
            joint_lo = rank(set(left[1]) | set(right[1]), masks)
            joint_hi = min(old_hi, rank(set(left[2]) | set(right[2]), masks))
            assert 0 <= joint_lo <= joint_hi <= old_hi
            assert joint_lo <= old_lo or old_lo < old_hi
            rows.append(dict(source=source, sha256=digest, cap=f"{cap:.5f}", all_cap_lo=old_lo,
                             all_cap_hi=old_hi, accept_state=left[0], reject_state=right[0],
                             accept_lo=accept_lo, accept_hi=min(old_hi, accept_hi),
                             reject_lo=reject_lo, reject_hi=min(old_hi, reject_hi),
                             joint_lo=joint_lo, joint_hi=joint_hi, interval_borderline=borderline,
                             uncertified_masks=len(set(left[2])-set(left[1]))+len(set(right[2])-set(right[1]))))
    assert len(rows)==330
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = process_time()
    rows = replay()
    import pressure_summary as audit
    assert audit.TOTAL_LPS < 26000 and process_time()-start < 240
    contents = table(rows)
    if args.verify:
        assert contents == OUT.read_text()
    else:
        OUT.write_text(contents)
    print("Rank intervals:", Counter((r["joint_lo"], r["joint_hi"]) for r in rows))
    print("Sublevel status:", Counter(r[k] for r in rows for k in ("accept_state", "reject_state")))
    print(audit.TOTAL_LPS, "LPs,", f"{process_time()-start:.2f} CPU seconds.")


if __name__ == "__main__":
    main()
