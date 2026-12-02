"""Validate two pressure-screen summaries on fresh unequal-strength Darcy solves."""
import argparse
from collections import Counter
from fractions import Fraction as F
from time import process_time

import numpy as np

from compromise import partition
from fixed_geometry import nominal_field
from heldout_pressure_acceptance import GUARD
from pair_transfer import Independent, N, Plenum
from pleasant_pressure_selection import mask_endpoints, table
from pressure_gap import read
from pressure_summary import HERE, HITS, HIT_MASKS, M, Q, asset_records, distinct_masks, integer_rank
from read_one import state
from read_one_study import write
from spe10 import pressure
from taper import COLS, GROUP, TOP

OUT = HERE / "unequal-screen.csv"
RANKS = HERE / "unequal-screen-winners.csv"
TRUTH = HERE / "unequal-screen-truth.json.gz"
CAPS = (1.04, 1.06, 1.08, 1.10)
PLANS = ("pair", "a_only", "b_only", "hit_only", "pair_8", "pair_12", "pair_16")


def contrasts(schedule):
    numerators = 2+((np.arange(M)+schedule)%2 == 0)
    return numerators, numerators/5


def screen(a_min, b_max, cap):
    lower, upper = 1/(1-a_min)-GUARD, 1+b_max+GUARD
    return "pass" if upper <= cap else "fail" if lower > cap else "unknown"


def quantization(value, maximum, bits):
    cell = maximum/(2**bits-1)
    delivered = cell*round(value/cell)
    lower, upper = max(0, delivered-cell/2-GUARD), min(maximum, delivered+cell/2+GUARD)
    assert lower-GUARD <= value <= upper+GUARD
    return lower, upper


def endpoints(hits, beta, lo, hi):
    weight = beta/(1-beta)
    a, b, h = np.max(hits*beta), np.max(hits*weight), np.max(hits)
    coarse_a = max(lo*beta)
    # Limits for the missing endpoint, conditional on the received maximum.
    possible_b = hi*weight >= b-GUARD
    possible_h = hi >= h-GUARD
    result = dict(pair=(max(0, a-GUARD), b+GUARD),
                  a_only=(max(0, a-GUARD), max(weight*np.minimum(hi, (a+GUARD)/beta))),
                  b_only=(max(coarse_a, max(0, b-GUARD)*min((1-beta)[possible_b])), b+GUARD),
                  hit_only=(max(coarse_a, max(0, h-GUARD)*min(beta[possible_h])),
                            max(weight*np.minimum(hi, h+GUARD))))
    for bits in (8, 12, 16):
        a_min, _ = quantization(a, float(max(beta)), bits)
        _, b_max = quantization(b, float(max(weight)), bits)
        result["pair_"+str(bits)] = (a_min, b_max)
    return a, b, result


def integer_allocation(field, record):
    groups = GROUP.reshape(field.shape)
    values = []
    for g, columns in enumerate(COLS):
        energies = [float(field[:, c][TOP[:, c] & (groups[:, c] == g)].sum()) for c in columns]
        shares = partition(energies, record["mass"][g])
        assert sum(shares) == record["mass"][g] and min(shares) >= 0
        values.extend(shares)
    return np.array(values, dtype=np.int64)


def check_winners(record, integer_hits, numerators):
    # beta and beta/(1-beta) weights, rescaled by 5 and 6 respectively.
    a_values = numerators*integer_hits
    b_values = np.where(numerators == 3, 9, 4)*integer_hits
    a, b = int(np.argmax(a_values)), int(np.argmax(b_values))
    a_gap, b_gap = (int(np.sort(vals)[-1]-np.sort(vals)[-2]) for vals in (a_values, b_values))
    directions = distinct_masks(record["mass"], record["background"])
    # Equal affine hit scores may still differ after multiplying by strength.
    # Recover the row for each index before deduplication when that occurs.
    if a not in directions or b not in directions:
        return a, b, a_gap, b_gap, 0
    independent = bool(a_gap and b_gap and integer_rank([directions[a], directions[b]]) == 2)
    return a, b, a_gap, b_gap, int(independent)


def solve(start):
    head_solver, flow_solver = Independent(N), Plenum()
    rows, winners, traces = [], [], []
    for source, digest, material, _ in asset_records():
        head, field = nominal_field(head_solver, material)
        flow, flow_field = nominal_field(flow_solver, material)
        np.testing.assert_allclose(head, flow, rtol=1e-8, atol=0)
        np.testing.assert_allclose(field, flow_field, rtol=1e-6, atol=1e-10)
        hits = np.sum(HIT_MASKS*field, axis=(1, 2))
        check_hits = np.sum(HIT_MASKS*flow_field, axis=(1, 2))
        np.testing.assert_allclose(hits, check_hits, rtol=0, atol=GUARD)
        record = state(field)
        lo, hi = mask_endpoints(record)
        lo, hi = np.maximum(0, lo), np.minimum(1, hi-1)
        assert np.all(lo <= hits) and np.all(hits <= hi)
        integer_hits = HITS@integer_allocation(field, record)+np.asarray(record["background"])
        for schedule in (0, 1):
            numerators, beta = contrasts(schedule)
            changed = material*(1-HIT_MASKS*beta[:, None, None])
            lhs = np.array([pressure(head_solver, candidate)/head for candidate in changed])
            rhs = np.array([flow_solver.pressure(candidate)/flow for candidate in changed])
            np.testing.assert_allclose(lhs, rhs, rtol=0, atol=GUARD)
            np.testing.assert_array_less(1/(1-beta*hits)-GUARD, np.minimum(lhs, rhs))
            np.testing.assert_array_less(np.maximum(lhs, rhs), 1+beta/(1-beta)*hits+GUARD)
            a, b, methods = endpoints(hits, beta, lo, hi)
            a_index, b_index, a_gap, b_gap, separate = check_winners(record, integer_hits, numerators)
            winners.append(dict(source=source, sha256=digest, schedule=schedule,
                                a_mask=a_index, b_mask=b_index, gap_a=str(F(a_gap, 5*Q)),
                                gap_b=str(F(b_gap, 6*Q)), rank_two=separate))
            traces.append(dict(source=source, sha256=digest, schedule=schedule, a=float(a), b=float(b),
                               head=lhs.tolist(), flow=rhs.tolist()))
            for cap in CAPS:
                truth = "pass" if max(lhs) <= cap else "fail"
                assert truth == ("pass" if max(rhs) <= cap else "fail")
                full = screen(max(0, a-GUARD), b+GUARD, cap)
                assert full == screen(max(0, max(beta*check_hits)-GUARD),
                                      max(beta/(1-beta)*check_hits)+GUARD, cap)
                checks = {key: screen(*methods[key], cap) for key in PLANS}
                assert checks["pair"] == full
                assert all(s == "unknown" or s == truth == full for s in checks.values())
                rows.append(dict(source=source, sha256=digest, schedule=schedule,
                                 cap=f"{cap:.2f}", truth=truth, **checks))
        assert process_time()-start < 240
    assert len(rows) == 760 and len(winners) == len(traces) == 190
    assert len(traces)*2*M+2*(len(traces)//2) == 12730
    return rows, winners, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = process_time()
    rows, winners, traces = solve(start)
    for path, cases in ((OUT, rows), (RANKS, winners)):
        contents = table(cases)
        if args.verify:
            assert path.read_text() == contents
        else:
            path.write_text(contents)
    if args.verify:
        assert traces == read(TRUTH.name)
    else:
        write(TRUTH, traces)
    for plan in PLANS:
        print(plan, Counter(r[plan] for r in rows))
    print(sum(r["rank_two"] for r in winners), "rank-two witnesses.",
          f"{process_time()-start:.2f} CPU seconds.")


if __name__ == "__main__":
    main()
