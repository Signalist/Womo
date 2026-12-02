"""Transfer two-pressure bounds to held valve angles using measured joint flows."""
import argparse
import csv
from fractions import Fraction as F
from io import StringIO
from itertools import combinations, pairwise
from time import process_time

from scipy.optimize import linprog

from four_channel_conditional_read import conductance_round
from valve_parallel_replay import HERE, get_pdf, points


SCALES = (F(2), F(5))  # L/min, arbitrary positive rescaling of the two coefficients
FLOW_GUARD = F(1, 10**9)  # tiny enlargement for raster arithmetic
MODES = {
    "linear": [(F(1), F(1))],
    "quadratic": [(F(2), F(2))],
    "common exponent": list(pairwise(F(i, 16) for i in range(16, 33))),
    "independent power outer": [(F(1), F(2))],
}


def raw_interval(point):
    return F(str(point.low))-FLOW_GUARD, F(str(point.high))+FLOW_GUARD


def observations(group):
    return {angle: tuple(raw_interval(p) for p in (branch, total, drop))
            for angle, (_, branch, total, drop) in group.items()}


def coefficients(record, exponents, inner=False):
    a,b = exponents
    bounds = []
    for (lo,hi), scale in zip(record[:2], SCALES, strict=True):
        x,y = lo/scale, hi/scale
        power_for_min = a if x >= 1 else b
        power_for_max = b if y >= 1 else a
        minimum = conductance_round(1/x, power_for_min)[int(inner)]
        maximum = conductance_round(1/y, power_for_max)[int(not inner)]
        bounds.append((minimum,maximum))
    return tuple(zip(*bounds, strict=True))


def constraints(rows, cases, exponents, inner=False):
    lines = [(-1,0,F(0)),(0,-1,F(0))]
    for case in cases:
        lo,hi = coefficients(rows[case], exponents, inner=inner)
        p0,p1 = rows[case][-1]
        lines.extend(((*lo,p1),(-hi[0],-hi[1],-p0)))
    return lines


def feasible_vertices(lines):
    candidates = set()
    for (a,b,c),(d,e,f) in combinations(lines,2):
        det = a*e-b*d
        if not det:
            continue
        x,y = (c*e-b*f)/det, (a*f-c*d)/det
        if all(i*x+j*y <= bound for i,j,bound in lines):
            candidates.add((x,y))
    return candidates


def interval_prediction(lines, exponents, observation, vertices):
    lows, highs = coefficients(observation, exponents)
    pred = (min(sum(u*v for u,v in zip(x,lows,strict=True)) for x in vertices),
            max(sum(u*v for u,v in zip(x,highs,strict=True)) for x in vertices))
    # Reconstruct the two optimizations independently in the resistance coefficients.
    for sign, coeff, expected in ((1,lows,pred[0]),(-1,highs,pred[1])):
        result = linprog([sign*float(z) for z in coeff],
                         A_ub=[[float(a),float(b)] for a,b,_ in lines],
                         b_ub=[float(c) for _,_,c in lines], bounds=(0,None), method="highs")
        assert result.success and abs(sign*result.fun-float(expected))<1e-6
    return pred


def verdict(rng, cap):
    if rng[1] <= cap:
        return "accept"
    if rng[0] > cap:
        return "reject"
    return "unresolved"


def compatible_exponent(rows, cases, name):
    if name == "independent power outer":
        return ""
    nodes = (F(1),) if name == "linear" else (F(2),) if name == "quadratic" else tuple(F(i,16) for i in range(16,33))
    for exponent in nodes:
        point = (exponent, exponent)
        if feasible_vertices(constraints(rows, cases, point, inner=True)):
            return str(exponent)
    return ""


def string(x):
    return f"{float(x):.6f}"


def transfer(records, cap):
    comparisons = []
    checked = 0
    for site, rows in records.items():
        for name, exponents in MODES.items():
            for calibration in ((0,), (0,60)):
                feasible = []
                for power in exponents:
                    lines = constraints(rows, calibration, power)
                    vertices = feasible_vertices(lines)
                    if vertices:
                        feasible.append((lines,power,vertices))
                    else:
                        result = linprog([0,0],
                                         A_ub=[[float(a),float(b)] for a,b,_ in lines],
                                         b_ub=[float(c) for _,_,c in lines],
                                         bounds=(0,None), method="highs")
                        assert result.status == 2, (site, name, calibration, result.message)
                        checked += 1
                for angle, record in rows.items():
                    if angle <= 60:
                        continue
                    empirical = record[-1]
                    if not feasible:
                        comparisons.append((site,name," ".join(map(str,calibration)),angle,*map(string,empirical),
                                            "","","",verdict(empirical,cap),"calibration inconsistent","",""))
                        continue
                    bounds = [interval_prediction(lines,power,record,vertices) for lines,power,vertices in feasible]
                    checked += 2*len(bounds)
                    estimate = (min(v[0] for v in bounds), max(v[1] for v in bounds))
                    disjoint = max(estimate[0]-empirical[1],empirical[0]-estimate[1],F(0))
                    witness = compatible_exponent(rows, (*calibration,angle), name)
                    assert not (disjoint and witness)
                    outcome, prediction = verdict(empirical,cap), verdict(estimate,cap)
                    comparisons.append((site,name," ".join(map(str,calibration)),angle,*map(string,empirical),
                                        *map(string,estimate),string(disjoint),outcome,prediction,
                                        int(outcome!=prediction and "unresolved" not in (outcome,prediction)),witness))
    return comparisons,checked


def overlapping(records, cap):
    rows = []
    for site, trace in records.items():
        for (angle_a,record_a),(angle_b,record_b) in combinations(trace.items(),2):
            first, second = (verdict(r[-1],cap) for r in (record_a, record_b))
            if {first,second} != {"accept","reject"}:
                continue
            overlap = [(max(a[0],b[0]), min(a[1],b[1])) for a,b in zip(record_a[:2],record_b[:2],strict=True)]
            if any(lo>hi for lo,hi in overlap):
                continue
            good,bad = (record_a,record_b) if first=="accept" else (record_b,record_a)
            separation = bad[-1][0]-good[-1][1]
            distance = max(abs(a-b) for u,v in zip(record_a[:2],record_b[:2],strict=True) for a in u for b in v)
            assert separation>0 and distance>0
            rows.append((site,angle_a,angle_b,first,second,*(string(x) for span in overlap for x in span),
                         string(separation),string(distance),string(separation/distance)))
    return rows


def archive(filename, columns, rows, verify):
    buffer = StringIO()
    writer = csv.writer(buffer,lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    path = HERE / f"valve-pressure-transfer-{filename}.csv"
    content = buffer.getvalue().encode()
    if verify:
        assert path.read_bytes()==content, path
    else:
        path.write_bytes(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    start = process_time()
    parsed = points(get_pdf())
    cap = 2*F(str(parsed["bare"][0][-1].value))
    records = {name:observations(group) for name,group in parsed.items()}
    assert sum(len(row) for row in records.values())==46
    rows, checked = transfer(records,cap)
    archive("holdout", ("layout","pressure_model","calibration_angles_deg","test_angle_deg",
                        "measured_lo_kpa","measured_hi_kpa","predicted_lo_kpa","predicted_hi_kpa",
                        "disjoint_gap_kpa","observed_cap_verdict","predicted_cap_verdict",
                        "opposite_definite_verdict","verified_compatible_exponent"), rows, args.verify)
    layout_rows = []
    for name, group in records.items():
        holdout = tuple(angle for angle in group if angle > 60)
        witness = compatible_exponent(group, (0, 60, *holdout), "common exponent")
        layout_rows.append((name, "0 60", " ".join(map(str,holdout)), witness))
        print(f"{name}: common model for all calibration and holdout intervals {witness or 'unverified'}")
    archive("layout", ("layout","calibration_angles_deg","holdout_angles_deg",
                       "verified_joint_compatible_exponent"), layout_rows, args.verify)
    overlap = overlapping(records,cap)
    archive("overlap", ("layout","first_angle_deg","second_angle_deg","first_cap_verdict","second_cap_verdict",
                        "shared_branch_flow_lo_lpm","shared_branch_flow_hi_lpm","shared_total_flow_lo_lpm",
                        "shared_total_flow_hi_lpm","pressure_gap_lower_kpa","flow_linf_gap_upper_lpm",
                        "pressure_lipschitz_lower_kpa_per_lpm"), overlap, args.verify)
    for row in rows:
        if row[1]=="common exponent" and row[2]=="0 60":
            print(*row)
    for row in overlap:
        print("overlap",*row)
    elapsed = process_time()-start
    assert elapsed<120
    print(f"{len(rows)} predictions, {checked} independent LP objectives, {elapsed:.3f} CPU seconds.")


if __name__=="__main__":
    main()
