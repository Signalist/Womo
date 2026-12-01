"""Joint error certificates and exact two-pressure countermodels on the source device."""
import argparse
import csv
from fractions import Fraction as F
from itertools import pairwise, product
from time import process_time

from scipy.optimize import linprog

from fixed_flow_four_channel import HERE, masks, read_pressures
from four_channel_conditional_read import (
    constraints, conductance_round, max_normalized_gap, parameter_edges,
)
from four_channel_matched_flow import Law
from four_channel_pressure_accuracy import ceil_grid, chart_pairs, save
from four_channel_shared_loss import CAPS, FOLDS, ORDER, PRESSURE_SCALE, cumulative_graph, gap_bounds


FLOW_RADII = tuple(F(s) / 100 for s in ("0", ".005", ".01", ".025", ".05", ".10", ".25", "1"))
NOMINAL_RADII = tuple(F(s) / PRESSURE_SCALE for s in ("0", ".25", ".5", "1", "2"))
TICK_MBAR = 100 * PRESSURE_SCALE
SHARE_GUARD = F(1, 10**10)
CASES = (2, 4, 5)


def verify_share_box(box, spans, ranges):
    """Recheck normalized graph ranges in the original branch coordinates."""
    rows = []
    for case, (lo, hi) in box.items():
        i, j = spans[case]
        mask = [int(i <= col < j) for col in range(4)]
        rows.append([-v for v in mask] + [float(lo)])
        if hi is not None:
            rows.append(mask + [-float(hi)])
    for case, interval in ranges.items():
        i, j = spans[case]
        objective = [int(i <= col < j) for col in range(5)]
        for sign, expected in zip((1, -1), interval, strict=True):
            result = linprog([sign * v for v in objective], A_ub=rows, b_ub=[0]*len(rows),
                             A_eq=[[1, 1, 1, 1, 0]], b_eq=[1], bounds=(0, None), method="highs")
            assert result.success and abs(sign * result.fun - float(expected)) < 3e-9
    return 2 * len(ranges)


def active_bounds(source, spans):
    lows, highs = {}, {}
    losses, exponents = parameter_edges(source, fine=True)
    checked = comparisons = 0
    for s, m in product(pairwise(losses), pairwise(exponents)):
        bounds = constraints(source, FOLDS["all pressures"], s, m, False)
        closed = cumulative_graph(bounds, spans)
        if closed is None:
            continue
        checked += 1
        totals = gap_bounds(closed, (0, 4))
        ranges = {}
        for k in CASES:
            i, j = spans[k]
            lo = -max_normalized_gap(closed, j, i, totals)[0]
            hi = max_normalized_gap(closed, i, j, totals)[0]
            lows[k] = min(lows.get(k, lo), lo)
            highs[k] = max(highs.get(k, hi), hi)
            ranges[k] = (lo, hi)
        if (checked - 1) % 251 == 0:
            comparisons += verify_share_box(bounds, spans, ranges)
    return {k: (lows[k], highs[k]) for k in CASES}, checked, comparisons


def transport_ratio(interval, movement):
    if movement == 0:
        return F(1)
    lo, hi = interval
    if not movement < min(lo, 1-hi):
        return None

    def f(x):
        return x**(-2) - 1

    return max(f(lo-movement)/f(lo), f(hi)/f(hi+movement))


def nominal_ratios(source, error):
    lo, hi = source[0]
    points = sorted({lo, hi} | {F(i, PRESSURE_SCALE)
                               for i in range(int(lo*PRESSURE_SCALE)+1, int(hi*PRESSURE_SCALE)+1)})
    order, target = [], []
    for left, right in (list(pairwise(points)) if lo != hi else [(lo, hi)]):
        opp_hi, opp_lo = min(hi, right+2*error), max(lo, left-2*error)
        # Both original ratios D5/D4 are increasing in their respective nominal pressures.
        reference = (source[5][0]-left)/(source[4][1]-left)
        opposing = (CAPS[5]-opp_hi)/(source[4][0]-opp_hi)
        order.append(reference/opposing)
        target.append((source[5][0]-right)/(CAPS[5]-opp_lo))
    return min(order), min(target)


def certainty_rows(source, weights, counts):
    exponent_bound = ceil_grid((source[5][1]-source[2][1]) / (source[4][0]-source[2][1]), 64)
    p, q = exponent_bound.numerator, exponent_bound.denominator
    d_i, d_j = (source[k][0]-source[0][1] for k in (4, 2))
    rows = []
    for nominal_error, flow_error in product(NOMINAL_RADII, FLOW_RADII):
        order, target = nominal_ratios(source, nominal_error)
        ratios = {k: transport_ratio(weights[k], 2*counts[k]*flow_error) for k in CASES}
        status, radius = "exponent order unresolved", ""
        if all(ratios.values()) and ratios[4]*ratios[5] < order:
            status = "pressure gap unresolved"

            def safe(ticks):
                pressure_diff = 2*(F(ticks, TICK_MBAR)+nominal_error)
                a, b = ratios[4]*(1+pressure_diff/d_i), ratios[2]*(1+pressure_diff/d_j)
                return ratios[5]**q * a**p * b**(p-q) < target**q

            if safe(0):
                lo, hi = 0, 1000
                assert not safe(hi)
                while hi-lo > 1:
                    mid = (lo+hi)//2
                    if safe(mid):
                        lo = mid
                    else:
                        hi = mid
                assert safe(lo) and not safe(lo+1)
                status, radius = "proved", f"{lo/100:.2f}"
        rows.append((f"{float(nominal_error*PRESSURE_SCALE):.2f}", f"{100*float(flow_error):.3f}", status, radius,
                     order, target, *(ratios[k] for k in CASES), exponent_bound))
    return rows


def fixed_reference_pairs(source, nominal, spans):
    references = [(v, law) for key, v, law, _ in chart_pairs() if key[0] == 5]
    archive = HERE / "four-channel-pressure-accuracy-adaptive.csv"
    with archive.open() as stream:
        row = next(csv.DictReader(stream))
    references.append((tuple(F(row[f"share_{branch}"]) for branch in ORDER),
                       Law(F(row["true_loss_normalized"]), F(1, 2), ())))
    for vector, law in references:
        assert law.reciprocal == F(1, 2)
        weights = {k: sum(vector[i:j]) for k, (i,j) in spans.items() if k < 6}
        pressures = {k: law.loss+(nominal-law.loss)*weights[k]**(-2) for k in weights}
        assert all(lo <= pressures[k] <= hi for k,(lo,hi) in enumerate(source))
        yield vector, weights, pressures, law.loss


def flow_search(source, nominal, references, opposing_cap):
    for r, (reference, _, truth, _) in enumerate(references):
        wa, wb, wc, wd = (float(v) for v in reference)
        v = float(nominal)
        for k in range(0, int(nominal * PRESSURE_SCALE), 5):
            s = k/PRESSURE_SCALE
            for index in range(128):
                n = 1 + index/128
                a = ((float(truth[2])-s)/(v-s))**(-1/n)
                b = ((float(truth[4])-s)/(v-s))**(-1/n)
                if not 0 < b < a < 1:
                    continue
                span1, span3 = [tuple(((float(p)-s)/(v-s))**(-1/n) for p in reversed(source[i]))
                                for i in (1,3)]
                cap_share = ((float(opposing_cap)-s)/(v-s))**(-1/n)
                lo = max(0, span1[0]-1+b, span3[0]+b-a, cap_share)
                hi = min(b, span1[1]-1+b, span3[1]+b-a)
                if hi <= lo:
                    continue
                z = min(hi, max(lo, (b-wa+wb)/2))
                diff = max(abs(x-y) for x,y in zip((wa,wb,wc,wd), (b-z,z,a-b,1-a), strict=True))
                yield diff, r, k, index


def share_span(pressure_range, nominal, s, exponent):
    lo, hi = pressure_range
    return (conductance_round((hi-s)/(nominal-s), 1/exponent)[1],
            conductance_round((lo-s)/(nominal-s), 1/exponent)[0])


def pressure_span(shares, nominal, s, exponent):
    lo, hi = shares
    return (s+(nominal-s)*conductance_round(hi, exponent)[0],
            s+(nominal-s)*conductance_round(lo, exponent)[1])


def flow_witness(guess, source, nominal, references, opposing_cap):
    _, r, k, index = guess
    true_vector, _, truth, _ = references[r]
    exponent, s = 1+F(index, 128), F(k, PRESSURE_SCALE)
    (al, ah), (bl, bh) = [conductance_round((truth[i]-s)/(nominal-s), 1/exponent) for i in (2,4)]
    if not 0 < bl <= bh < al <= ah < 1:
        return None
    (l1, h1), (l3, h3) = [share_span(source[i], nominal, s, exponent) for i in (1,3)]
    lower = max(SHARE_GUARD, l1-1+bh, l3+bh-al,
                conductance_round((opposing_cap-s)/(nominal-s), 1/exponent)[1]+SHARE_GUARD)
    upper = min(bl-SHARE_GUARD, h1-1+bl, h3+bl-ah)
    if lower > upper:
        return None
    w1,w4,_,_ = true_vector  # ORDER = (1, 4, 3, 2)
    z = min(upper, max(lower, (min(bl-w1, w4)+max(bh-w1, w4))/2))
    alternate = ((bl-z, bh-z), (z,z), (al-bh, ah-bl), (1-ah,1-al))
    delta = max(max(abs(w-a), abs(w-b)) for w,(a,b) in zip(true_vector, alternate, strict=True))
    # The symbolic alternate shares sum to one and make cases 2 and 4 exact by construction.
    assert sum(v[0] for v in alternate) <= 1 <= sum(v[1] for v in alternate)
    assert all(v[0] > 0 for v in alternate)
    signatures = [(1-bh+z, 1-bl+z), (al-bh+z, ah-bl+z), (z,z)]
    pressures = [pressure_span(span, nominal, s, exponent) for span in signatures]
    for i,(a,b) in zip((1,3), pressures[:2], strict=True):
        assert source[i][0] <= a <= b <= source[i][1]
    assert pressures[2][1] < opposing_cap
    return delta/2, r, s, exponent, z, alternate, pressures


def nominal_search(source, nominal, references, opposing_cap):
    for r, (_,weights,truth,_) in enumerate(references):
        for index in range(128):
            n = 1 + index/128
            g = {k: float(w)**(-n)-1 for k,w in weights.items()}
            head = float(truth[4]-truth[2])/(g[4]-g[2])
            p0 = float(truth[2])-head*g[2]
            p = {k:p0+head*g[k] for k in (0,1,3,5)}
            if p0 <= head or p[5] > float(opposing_cap):
                continue
            if all(float(source[k][0]) <= p[k] <= float(source[k][1]) for k in (0,1,3)):
                yield abs(p0-float(nominal)), r, index


def nominal_witness(guess, source, nominal, references, opposing_cap):
    _, r, index = guess
    _,weights,truth,_ = references[r]
    exponent = 1+F(index,128)
    g = {k:tuple(v-1 for v in conductance_round(w, exponent)) for k,w in weights.items()}
    a,b = g[2]
    c,d = g[4]
    assert c>b>0
    head = (truth[4]-truth[2])/(d-a), (truth[4]-truth[2])/(c-b)
    pressures = {}
    for k in (0,1,3,5):
        products = [x*(y-z) for x,y,z in product(head,g[k],g[2])]
        pressures[k] = (truth[2]+min(products),truth[2]+max(products))
    p0 = pressures[0]
    if p0[0] <= head[1] or pressures[5][1] >= opposing_cap:
        return None
    if any(not source[k][0] <= pressures[k][0] <= pressures[k][1] <= source[k][1] for k in (0,1,3)):
        return None
    return max(abs(p-nominal) for p in p0)/2, r, exponent, p0, head, pressures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = process_time()
    data, radius = read_pressures()
    nominal = data[0][0]/PRESSURE_SCALE
    source = [((p-radius)/PRESSURE_SCALE,(p+radius)/PRESSURE_SCALE) for p,_ in data]
    active = [set(ORDER)-set(blocked) for blocked in masks()]
    pos = [[i for i, branch in enumerate(ORDER) if branch in group] for group in active]
    spans = {i:(min(v),max(v)+1) for i,v in enumerate(pos)}
    assert all(set(ORDER[slice(*spans[k])]) == g for k,g in enumerate(active))
    counts = {k:min(len(active[k]),4-len(active[k])) for k in CASES}
    bounds, boxes, lp_comparisons = active_bounds(source, spans)
    rows = certainty_rows(source, bounds, counts)
    exact_rows = certainty_rows([(nominal,nominal), *source[1:]], bounds, counts)
    assert exact_rows[0][3] == "1.25"
    save("nominal-noise-budget", ("nominal_pressure_radius_mbar","branch_flow_radius_percent",
                                 "status","proved_calibration_pressure_radius_mbar",
                                 "exponent_order_ratio","target_required_ratio","transport_2","transport_4",
                                 "transport_5","calibration_sensitivity_bound"), rows, args.verify)
    save("nominal-noise-active-shares", ("case","outer_min","outer_max","active_count","complement_count"),
         [(k,*bounds[k],len(active[k]),4-len(active[k])) for k in CASES], args.verify)
    references = list(fixed_reference_pairs(source, nominal, spans))
    witness_rows = []
    flow_count = pressure_count = 0
    for cap in (CAPS[5], F(249, 100)):
        flow = [w for guess in sorted(flow_search(source, nominal, references, cap))[:48]
                if (w := flow_witness(guess, source, nominal, references, cap)) is not None]
        pressure = [w for guess in sorted(nominal_search(source, nominal, references, cap))[:48]
                    if (w := nominal_witness(guess, source, nominal, references, cap)) is not None]
        flow_count += len(flow)
        pressure_count += len(pressure)
        if flow:
            e, r, s, n, z, alternate, predictions = min(flow)
            vector, _, truth, s_ref = references[r]
            witness_rows.append(("nominal flow", cap, e, r, s_ref, n, nominal, s, z, tuple(vector),
                                 alternate, tuple(truth.values()), (2, 4), predictions))
            print(f"Exact 2,4 pressures with flow error radius {100*float(e):.6f}% and opposing target"
                  f" <= {1000*float(predictions[2][1]):.6f} mbar.")
        if pressure:
            e, r, n, p0, head, predictions = min(pressure)
            vector, _, truth, s_ref = references[r]
            witness_rows.append(("nominal pressure", cap, e, r, s_ref, n, p0, head, "", tuple(vector),
                                 tuple(vector), tuple(truth.values()), (2, 4), tuple(predictions.items())))
            print(f"Exact 2,4 pressures with nominal pressure radius {1000*float(e):.6f} mbar and opposing target"
                  f" <= {1000*float(predictions[5][1]):.6f} mbar.")
    save("nominal-noise-witnesses", ("uncertain_quantity","witness_search_cap_normalized","verified_error_radius_normalized","reference_index",
                                    "reference_loss","opposing_exponent","opposing_nominal_pressure_or_interval",
                                    "opposing_shared_loss_or_residual_head_interval","opposing_branch4",
                                    "reference_share_vector","opposing_share_intervals","reference_pressures",
                                    "matched_calibration_masks","opposing_checked_pressure_intervals"),
         witness_rows,args.verify)
    for row in rows:
        if row[2]=="proved":
            print("safe",*row[:4])
    elapsed = process_time()-start
    assert elapsed<120
    print(f"{boxes} feasible source boxes; {lp_comparisons} independent share LPs; {flow_count} exact flow and {pressure_count} exact pressure witnesses checked.")
    print(f"CPU seconds: {elapsed:.3f}.")


if __name__=="__main__":
    main()
