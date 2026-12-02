"""Compare exact and tagged pressure summaries at a locked mild contrast."""
import argparse
from collections import Counter
from fractions import Fraction as F
from time import process_time

import numpy as np

from pair_transfer import Independent, N, Plenum
from pleasant_pressure_selection import mask_endpoints, table
from pressure_gap import read
from pressure_summary import HERE, HITS, M, Q, asset_records
from read_one import state
from read_one_study import write
from unequal_screen import (CAPS, GUARD, PLANS, blocked_pressures, endpoints,
                            integer_allocation, nominal_trials, screen, winning_slopes)

OUT = HERE / "mild-screen.csv"
RECORDS = HERE / "mild-screen-records.csv"
TRUTH = HERE / "mild-screen-truth.json.gz"
STRENGTHS = (F(1, 2), F(21, 40))
MAX_CAP = float(1/(1-STRENGTHS[1]))
MAX_VALUES = (float(STRENGTHS[1]), float(STRENGTHS[1]/(1-STRENGTHS[1])))
PRECISION = (8, 12, 16)
ARMS = PLANS + tuple(f"tag_{b}" for b in PRECISION)


def pack(values, maxima, bits):
    codes = [round(value/(maximum/(2**bits-1))) for value, maximum in zip(values, maxima, strict=True)]
    assert all(0 <= code < 2**bits for code in codes)
    return "".join(f"{code:0{bits}b}" for code in codes)


def tagged_packet(hits, beta, bits):
    weights = beta/(1-beta)
    a_hit, b_hit = int(np.argmax(hits*beta)), int(np.argmax(hits*weights))
    if beta[a_hit] == beta[b_hit]:
        group = int(beta[a_hit] > float(STRENGTHS[0]))
        group_hit = max(hits[beta == beta[a_hit]])
        return f"{group:02b}"+pack([group_hit], [1], bits)
    return "10"+pack([hits[a_hit]*beta[a_hit], hits[b_hit]*weights[b_hit]], MAX_VALUES, bits)


def unpack(packet, maxima, bits):
    assert len(packet) == bits*len(maxima)
    levels = 2**bits-1
    bounds = []
    for i, maximum in enumerate(maxima):
        code = int(packet[i*bits:(i+1)*bits], 2)
        cell = maximum/levels
        delivered = cell*code
        lo = max(0, delivered-cell/2-GUARD)
        hi = min(maximum, delivered+cell/2+GUARD)
        bounds.append((lo, hi))
    return bounds


def decode_tagged(packet, bits):
    tag = int(packet[:2], 2)
    if tag in (0, 1):
        strength = float(STRENGTHS[tag])
        (lo, hi), = unpack(packet[2:], [1], bits)
        return max(0, strength*lo-GUARD), strength/(1-strength)*hi+GUARD
    assert tag == 2
    (lower, _), (_, upper) = unpack(packet[2:], MAX_VALUES, bits)
    return lower, upper


def interval(endpoints):
    lower, upper = endpoints
    return max(1, min(MAX_CAP, 1/(1-lower)-GUARD)), max(1, min(MAX_CAP, 1+upper+GUARD))


def missing_intervals(methods):
    result = {}
    left, right = interval(methods["pair"])
    for single in ("a_only", "b_only", "hit_only"):
        lo, hi = interval(methods[single])
        assert lo <= left+3*GUARD and hi >= right-3*GUARD
        result[single+"_pass_loss"] = f"{max(0, hi-right):.10f}"
        result[single+"_fail_loss"] = f"{max(0, left-lo):.10f}"
    return result


def panel(start):
    engines = Independent(N), Plenum()
    rows, records, traces = [], [], []
    for source, digest, material, _ in asset_records():
        scale, field, hits, independent_hits = nominal_trials(engines, material)
        regional = state(field)
        lo, hi = mask_endpoints(regional)
        lo, hi = np.maximum(0, lo), np.minimum(1, hi-1)
        assert np.all(lo <= hits) and np.all(hits <= hi)
        digital_hits = HITS@integer_allocation(field, regional)+np.asarray(regional["background"])
        for schedule in (0, 1):
            strong = (np.arange(M)+schedule)%2 == 0
            beta = np.where(strong, float(STRENGTHS[1]), float(STRENGTHS[0]))
            weight = beta/(1-beta)
            a, b, methods = endpoints(hits, beta, lo, hi)
            lhs, rhs = blocked_pressures(engines, material, scale, hits, beta)
            selected = [tagged_packet(hits, beta, bits) for bits in PRECISION]
            tag = int(selected[0][:2], 2)
            assert all(int(selected[i][:2], 2) == tag for i in range(len(PRECISION)))
            for bits, frame in zip(PRECISION, selected, strict=True):
                method = decode_tagged(frame, bits)
                assert len(frame) == 2 + bits * (2 if tag == 2 else 1)
                assert method[0] <= a+GUARD and method[1] >= b-GUARD
                methods[f"tag_{bits}"] = method
                if tag == 2:
                    np.testing.assert_allclose(method, methods[f"pair_{bits}"], rtol=0, atol=1e-14)
            a_index, b_index, a_gap, b_gap, rank_two = winning_slopes(
                regional, np.where(strong, 21, 20)*digital_hits, np.where(strong, 21, 19)*digital_hits)
            identity = dict(source=source, sha256=digest, schedule=schedule)
            records.append(dict(**identity, tag=tag, a_mask=a_index, b_mask=b_index,
                                gap_a=str(F(a_gap, 40*Q)), gap_b=str(F(b_gap, 19*Q)), rank_two=rank_two,
                                bit_8=selected[0], bit_12=selected[1], bit_16=selected[2],
                                **missing_intervals(methods)))
            traces.append(dict(**identity, a=float(a), b=float(b), head=lhs.tolist(), flow=rhs.tolist()))
            for cap in CAPS:
                truth = "pass" if max(lhs) <= cap else "fail"
                assert truth == ("pass" if max(rhs) <= cap else "fail")
                full = screen(max(0, a-GUARD), b+GUARD, cap)
                assert full == screen(max(0, max(beta*independent_hits)-GUARD),
                                      max(weight*independent_hits)+GUARD, cap)
                checks = {key: screen(*methods[key], cap) for key in ARMS}
                assert checks["pair"] == full
                assert all(s == "unknown" or s == truth == full for s in checks.values())
                rows.append(dict(**identity, cap=f"{cap:.2f}", truth=truth, **checks))
        assert process_time()-start < 240
    assert len(rows) == 760 and len(records) == len(traces) == 190
    assert 2*M*len(traces) + len(traces) == 12730
    return rows, records, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = process_time()
    rows, records, traces = panel(start)
    for path, data in ((OUT, rows), (RECORDS, records)):
        contents = table(data)
        if args.verify:
            assert path.read_text() == contents
        else:
            path.write_text(contents)
    if args.verify:
        assert traces == read(TRUTH.name)
    else:
        write(TRUTH, traces)
    for name in ARMS:
        print(name, Counter(row[name] for row in rows))
    print("Tags:", Counter(row["tag"] for row in records))
    print(sum(row["rank_two"] for row in records), "rank-two winners;",
          f"{process_time()-start:.2f} CPU seconds.")


if __name__ == "__main__":
    main()
