"""Certify adaptive linear-read lower bounds with exact coactive mask witnesses."""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
from time import process_time

import numpy as np
from scipy.optimize import linprog

from compromise import partition
from fixed_cap_linear import OUT as FIXED, facets, peak_range, rank
from fixed_geometry import nominal_field
from pair_transfer import Independent, N
from pleasant_pressure_selection import table
from pressure_gap import read
from pressure_summary import GROUPS, HERE, HITS, M, Q, SLICES, asset_records, distinct_masks
from read_one import state
from read_one_study import write

OUT = HERE / "adaptive-cap-linear.csv"
PROOF = HERE / "adaptive-cap-witnesses.json.gz"
MASK_SUPPORT = tuple(np.flatnonzero(row).tolist() for row in HITS)
CALLS = 0


def exact_scores(point, background):
    return [int(b)+sum(point[k] for k in js) for b, js in zip(background, MASK_SUPPORT, strict=True)]


def transversal(rows, values, dimension):
    """Solve the equalities while leaving free corrections at zero."""
    pivots = {}
    for coefficients, value in zip(rows, values, strict=True):
        row = {j: F(a) for j, a in enumerate(coefficients) if a}
        while row:
            j = min(row)
            lead = row[j]
            if j not in pivots:
                pivots[j] = ({k: a/lead for k, a in row.items()}, value/lead)
                break
            basis, rhs = pivots[j]
            value -= lead*rhs
            for k, a in basis.items():
                updated = row.get(k, 0)-lead*a
                if updated:
                    row[k] = updated
                else:
                    row.pop(k, None)
        else:
            if value:
                return None
    delta = [F(0)]*dimension
    for j in sorted(pivots, reverse=True):
        row, value = pivots[j]
        delta[j] = value-sum(a*delta[k] for k, a in row.items() if k > j)
    return delta


class Boundary:
    def __init__(self, masses, background, slopes, threshold):
        self.masses = masses
        self.background = background
        self.slopes = slopes
        self.threshold = threshold
        self.q = np.asarray(masses)/Q
        self.dim = HITS.shape[1]
        self.enable = np.column_stack((HITS, np.zeros(M)))
        self.region = np.column_stack((GROUPS, np.zeros(len(masses))))
        self.rhs = np.array([float(threshold-int(b))/Q for b in background])
        floor = np.concatenate([np.full(sl.stop-sl.start, m/(Q*(sl.stop-sl.start)))
                                for sl, m in zip(SLICES, masses, strict=True)])
        self.constraints = np.vstack((self.enable, np.column_stack((-np.eye(self.dim), floor))))
        self.stop = np.r_[self.rhs, np.zeros(self.dim)]
        self.objective = np.r_[np.zeros(self.dim), -1]
        self.project = [(sl, tuple(range(sl.start, sl.stop-1)))
                        for sl, m in zip(SLICES, masses, strict=True) if m]
        self.tangent_dim = sum(len(coords) for _, coords in self.project)

    def checked(self, point):
        for sl, mass in zip(SLICES, self.masses, strict=True):
            if sum(point[sl]) != mass or (min(point[sl]) <= 0 if mass else any(point[sl])):
                return None
        scores = exact_scores(point, self.background)
        if max(scores) != self.threshold:
            return None
        return [i for i in self.slopes if scores[i] == self.threshold]

    def reconstruct(self, numeric, selected):
        scale = 2**30
        rounded = []
        for sl, mass in zip(SLICES, self.masses, strict=True):
            rounded.extend(F(int(v), scale) for v in partition(numeric[sl], mass*scale))
        scores = exact_scores(rounded, self.background)
        for tolerance in (2e-10, 1e-9, 2e-8):
            near = {k for k in self.slopes if abs(float(scores[k]-self.threshold))/Q < tolerance}
            tying = sorted(set(selected) | near)
            delta = transversal([self.slopes[k] for k in tying],
                                [self.threshold-scores[k] for k in tying], self.tangent_dim)
            if delta is None:
                continue
            point = rounded.copy()
            cursor = 0
            for sl, coords in self.project:
                for k in coords:
                    point[k] += delta[cursor]
                    point[sl.stop-1] -= delta[cursor]
                    cursor += 1
            active = self.checked(point)
            if active is not None and set(selected) <= set(active):
                return point, active
        return None

    def candidate(self, selection):
        global CALLS
        CALLS += 1
        result = linprog(self.objective, A_ub=self.constraints, b_ub=self.stop,
                         A_eq=np.vstack((self.region, self.enable[selection])),
                         b_eq=np.r_[self.q, self.rhs[selection]],
                         bounds=[(0, None)]*self.dim+[(0, 1)], method="highs")
        if result.status == 2:
            return None
        assert result.success, result.message
        if result.x[-1] <= 1e-8:
            return None
        return self.reconstruct(result.x[:self.dim], selection)

    def find(self, facets):
        if not facets:
            return 0, None
        verified = self.candidate(facets)
        if verified:
            return rank(verified[1], self.slopes), verified
        chosen = []
        best_rank, best = 0, None
        for j in facets:
            if best and j in best[1] and set(chosen) <= set(best[1]):
                candidate = best
            else:
                candidate = self.candidate([*chosen, j])
            if candidate:
                chosen.append(j)
                current = rank(candidate[1], self.slopes)
                if current >= best_rank:
                    best_rank, best = current, candidate
        return best_rank, best


def exact_witness(digest, cap, key, boundary, verified):
    if verified is None:
        return None
    point, active = verified
    assert boundary.checked(point) == active
    return dict(sha256=digest, cap=cap, cutoff=key, active=active, point=[str(q) for q in point])


def replay(start):
    with FIXED.open() as f:
        previous = {(d["sha256"], d["cap"]): d for d in csv.DictReader(f)}
    fields = Independent(N)
    rows, witnesses = [], []
    for source, digest, material, _ in asset_records():
        _, field = nominal_field(fields, material)
        record = state(field)
        masses = record["mass"]
        background = np.array(record["background"], dtype=np.int64)
        slopes = distinct_masks(masses, background)
        limits = peak_range(masses, background)
        for old in (r for (key, _), r in previous.items() if key == digest):
            cap = F(old["cap"])
            upper = int(old["joint_hi"])
            assert old["joint_lo"] == old["joint_hi"]
            lower = {}
            for name, cutoff in (("accept", Q*(cap-1)), ("reject", Q*2*(1-1/cap))):
                kind, indices, possible = facets(cutoff, masses, background, slopes, limits)
                assert kind == old[name+"_state"] and indices == possible
                assert rank(indices, slopes) == int(old[name+"_lo"])
                boundary = Boundary(masses, background, slopes, cutoff)
                lower[name], witness = boundary.find(indices)
                proof = exact_witness(digest, old["cap"], name, boundary, witness)
                if proof is not None:
                    witnesses.append(proof)
            best = max(lower.values())
            assert best <= upper
            rows.append(dict(source=source, sha256=digest, cap=old["cap"], accept_lower=lower["accept"],
                             reject_lower=lower["reject"], adaptive_lo=best, adaptive_hi=upper,
                             exact=int(best==upper)))
        assert process_time()-start < 240
    assert len(rows)==330
    return rows, witnesses


def verify_parallel_margin():
    for n in range(2, 65):
        accept_upper = 1+F(1, n)
        outside_share = (2-F(1, 4*n))/n
        reject_lower = 1/(1-outside_share/2)
        cap = (accept_upper+F(n, n-1))/2
        margin = F(1, 4*n*(n-1))
        assert 0 < outside_share < 1
        assert accept_upper <= cap-margin < cap+margin <= reject_lower
    # A concrete same-read pair when the third branch is read in a triple.
    inside = (F(1, 3),)*3
    outside = (F(23, 36), F(1, 36), F(1, 3))
    assert sum(inside) == sum(outside) == 1 and inside[2] == outside[2]
    assert 1+max(inside) == F(4, 3) < F(17, 12) < F(72, 49) == 1/(1-max(outside)/2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = process_time()
    verify_parallel_margin()
    rows, proofs = replay(start)
    import pressure_summary as audit
    assert audit.TOTAL_LPS+CALLS < 24000 and process_time()-start < 240
    contents = table(rows)
    if args.verify:
        assert contents == OUT.read_text()
        assert proofs == read(PROOF.name)
    else:
        OUT.write_text(contents)
        write(PROOF, proofs)
    print(len(proofs), "exact witnesses;", sum(r["exact"] for r in rows), "closed adaptive counts")
    print("Adaptive lower histogram:", Counter(r["adaptive_lo"] for r in rows))
    print(audit.TOTAL_LPS+CALLS, "LPs,", f"{process_time()-start:.2f} CPU seconds.")


if __name__ == "__main__":
    main()
