"""Check read selection on two three-branch regions with crossing obstructions."""
import argparse
import csv
from fractions import Fraction as F
from io import StringIO
from itertools import product
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linprog

from regional_read_regret import pressure

NAMES = "abcxyz"
GROUPS = (tuple(range(3)), tuple(range(3, 6)))
Q, R = F(3, 5), F(2, 5)
TOTALS = (Q, R)
MASKS = ("bc", "ab", "cx", "ay", "yz")
MATRIX = np.array([[name in mask for name in NAMES] for mask in MASKS], dtype=float)
REGIONS = np.array([[i in group for i in range(6)] for group in GROUPS], dtype=float)
BETA = F(1, 2)
H = F(3, 4)
INCREMENT = F(1, 250)
HERE = Path(__file__).resolve().parent

# Each witness gives the changing coordinate, then the three replies and their
# exact conditional optima. The last reply is included even when its observed
# branch uses the entire region.
WITNESSES = {
    "a": ("b", (F(4, 15), F(1, 3), Q), (F(1, 3), F(1, 3), Q)),
    "b": ("c", (F(0), F(1, 15), Q), (F(1, 3), F(1, 3), Q)),
    "c": ("x", (F(1, 3), R, Q), (F(11, 30), R, Q)),
    "y": ("x", (F(0), F(1, 15), R), (F(1, 3), F(1, 3), F(1, 2))),
    "z": ("y", (F(0), F(1, 3), R), (R, F(1, 3), R)),
}


def peak(state):
    return max(sum(state[NAMES.index(name)] for name in mask) for mask in MASKS)


def total(read):
    return TOTALS[read // 3]


def lp(read, reply, cap=None, coord=None, sign=1):
    eq = np.vstack((REGIONS, np.eye(6)[read]))
    eq_rhs = [Q, R, reply]
    if cap is None:
        objective = [0] * 6 + [1]
        matrix = np.column_stack((MATRIX, -np.ones(len(MASKS))))
        result = linprog(objective, A_eq=np.pad(eq, ((0, 0), (0, 1))), b_eq=eq_rhs,
                         A_ub=matrix, b_ub=np.zeros(len(MASKS)), bounds=(0, None))
    else:
        objective = sign * np.eye(6)[coord]
        result = linprog(objective, A_eq=eq, b_eq=eq_rhs, A_ub=MATRIX,
                         b_ub=np.full(len(MASKS), cap, dtype=float), bounds=(0, None))
    assert result.success, result.message
    return sign * result.fun


def intervals(delta):
    # Bounds follow by adding the mask inequalities cx and yz for the
    # remaining conductance, and using ab or bc for the remaining local share.
    return {
        "a": ((F(1, 15)-2*delta, Q), (F(0), delta), (F(0), F(0))),
        "b": ((F(4, 15)-delta, F(4, 15)+2*delta),
              (F(4, 15)-delta, F(4, 15)+2*delta), (F(0), F(0))),
        "c": ((F(1, 30)-delta, R), (F(0), delta), (F(0), delta)),
        "y": ((F(1, 15)-delta, F(1, 15)+2*delta),
              (F(1, 15)-delta, F(1, 15)+2*delta), (F(0), F(0))),
        "z": ((F(1, 5)-2*delta, R), (F(0), delta), (F(0), F(0))),
    }


def exclusion_gap(values, bounds):
    left, middle, right = values
    weight = (right-middle)/(right-left)
    line_lo = weight*bounds[0][0] + (1-weight)*bounds[2][0]
    line_hi = weight*bounds[0][1] + (1-weight)*bounds[2][1]
    return max(line_lo-bounds[1][1], bounds[1][0]-line_hi)


def raw_upper(read, reply):
    residual = [mass-(reply if read in group else 0)
                for mass, group in zip(TOTALS, GROUPS, strict=True)]
    destinations = [[i for i in group if i != read] for group in GROUPS]
    peaks = []
    for pair in product(*destinations):
        state = [F(0)]*6
        state[read] = reply
        for i, mass in zip(pair, residual, strict=True):
            state[i] = mass
        peaks.append(peak(state))
    return max(peaks)


def upper(name, reply):
    if name in "ac":
        return max(Q, R+reply, 1-reply)
    if name == "b":
        return max(Q, 1-reply)
    if name in "xy":
        return max(Q, Q+reply, 1-reply)
    return max(Q, 1-reply)


def survival(value, end):
    remaining = max(F(0), min(end, end-value))
    return (remaining/end)**2


def unresolved(name, hit_cap):
    end = total(NAMES.index(name))
    gap = 1-hit_cap
    if name in "bz":
        return 1-survival(gap, end)
    if gap*2 >= end:
        return F(1)
    return 1-survival(gap, end)+survival(end-gap, end)


def integrated_unresolved(read, hit_cap):
    end = total(read)
    knots = sorted({t for t in (F(0), 1-hit_cap, end+hit_cap-1, end) if 0 <= t <= end})
    return sum(survival(lo, end)-survival(hi, end)
               for lo, hi in zip(knots, knots[1:]) if raw_upper(read, (lo+hi)/2) > hit_cap)


def verify():
    bounds = intervals(INCREMENT)
    for name, (coord, values, optima) in WITNESSES.items():
        read, index = NAMES.index(name), NAMES.index(coord)
        assert exclusion_gap(values, bounds[name]) > 0
        for reply, expected, (lo, hi) in zip(values, optima, bounds[name], strict=True):
            assert abs(lp(read, reply)-float(expected)) < 1e-9
            assert lp(read, reply, expected+INCREMENT, index) >= float(lo)-1e-9
            assert lp(read, reply, expected+INCREMENT, index, sign=-1) <= float(hi)+1e-9

    cap_band = [Q + i*(F(4, 5)-Q)/16 for i in range(17)]
    with StringIO(newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("read", "affine_pressure_excess_lower_over_nominal",
                         "cap_over_nominal", "unresolved_fraction_uniform"))
        for read, name in enumerate(NAMES):
            end = total(read)
            knots = {end*i/32 for i in range(33)} | {end/2, F(1, 15)}
            for hit_cap in cap_band:
                knots.update(t for t in (1-hit_cap, end+hit_cap-1) if 0 <= t <= end)
                assert unresolved(name, hit_cap) == integrated_unresolved(read, hit_cap)
            for t in knots:
                assert raw_upper(read, t) == upper(name, t)
                assert lp(read, t) <= float(Q)+1e-9
                if name == "x":
                    candidate = ((Q+t)/2, F(0), (Q-t)/2, t, F(0), R-t)
                    optimum = max((Q+t)/2, R-t)
                    assert peak(candidate) == optimum
                    assert abs(lp(read, t)-float(optimum)) < 1e-9
            writer.writerow((name, 0 if name == "x" else BETA*INCREMENT,
                             pressure(H, BETA), unresolved(name, H)))
        result = file.getvalue()

    for h in cap_band[:-1]:
        assert unresolved("x", h) == 1
        assert all(unresolved("b", h) < unresolved(name, h) for name in NAMES if name != "b")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    start = process_time()
    path = HERE / "regional-cap-observation.csv"
    output = verify()
    if args.verify:
        assert path.read_text() == output
    else:
        path.write_text(output)
    print(output, end="")
    elapsed = process_time()-start
    assert elapsed < 120
    print(f"Six reads checked against the original footprints in {elapsed:.3f} CPU seconds.")
