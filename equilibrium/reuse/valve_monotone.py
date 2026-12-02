"""Exact pressure constraints for two additive monotone flow losses."""

import argparse
import csv
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from valve_parallel_replay import get_pdf, points
from valve_pressure_transfer import observations, verdict


HERE = Path(__file__).resolve().parent


def constraints(records, calibration, *, slope=False):
    angles = tuple(records)
    names = ["0"] + [f"{label}{i}" for i in angles for label in ("B", "-T")]
    nodes = {i: (2 * j + 1, 2 * j + 2) for j, i in enumerate(angles)}
    edges = []
    for angle, (b, t) in nodes.items():
        edges.extend(((b, 0, F(0), False), (0, t, F(0), False)))
        if slope:
            edges.extend(((0, b, F(0), records[angle][0][1]),
                          (t, 0, F(0), records[angle][1][1])))
        if angle in calibration:
            low, high = records[angle][-1]
            edges.extend(((t, b, high, not slope), (b, t, -low, not slope)))
    for i in angles:
        for j in angles:
            if i == j:
                continue
            if slope:
                edges.extend((
                    (nodes[i][0], nodes[j][0], F(0), max(F(0), records[j][0][1] - records[i][0][0])),
                    (nodes[j][1], nodes[i][1], F(0), max(F(0), records[j][1][1] - records[i][1][0])),
                ))
            elif records[i][0][1] <= records[j][0][0]:
                edges.append((nodes[j][0], nodes[i][0], F(0), False))
            if not slope and records[i][1][1] <= records[j][1][0]:
                edges.append((nodes[i][1], nodes[j][1], F(0), False))
    return names, nodes, edges


def closure(size, edges, slack=F(0)):
    distance = [[None] * size for _ in range(size)]
    for i in range(size):
        distance[i][i] = F(0)
    for i, j, value, adjustable in edges:
        candidate = value + slack * adjustable
        if distance[i][j] is None or candidate < distance[i][j]:
            distance[i][j] = candidate
    for k in range(size):
        for i in range(size):
            if distance[i][k] is None:
                continue
            for j in range(size):
                if distance[k][j] is None:
                    continue
                candidate = distance[i][k] + distance[k][j]
                if distance[i][j] is None or candidate < distance[i][j]:
                    distance[i][j] = candidate
    return distance if all(distance[i][i] >= 0 for i in range(size)) else None


def negative_cycle(size, edges, slack):
    value = [F(0)] * size
    predecessor = [-1] * size
    for _ in range(size):
        changed = None
        for index, (i, j, weight, flag) in enumerate(edges):
            candidate = value[i] + weight + slack * flag
            if candidate < value[j]:
                value[j] = candidate
                predecessor[j] = index
                changed = j
        if changed is None:
            return ()
    for _ in range(size):
        idx = predecessor[changed]
        assert idx >= 0
        changed = edges[idx][0]
    start = changed
    cycle = []
    while True:
        edge = edges[predecessor[changed]]
        cycle.append(edge)
        changed = edge[0]
        if changed == start:
            break
    assert sum(weight + slack * flag for _, _, weight, flag in cycle) < 0
    return tuple(reversed(cycle))


def lp(size, edges, test=None, sign=1):
    estimate_slack = test is None
    count = size + int(estimate_slack)
    coefficients = np.zeros((len(edges), count))
    rhs = np.zeros(len(edges))
    for idx, (i, j, bound, adjustable) in enumerate(edges):
        coefficients[idx, j] += 1
        coefficients[idx, i] -= 1
        if estimate_slack and adjustable:
            coefficients[idx, -1] = -float(adjustable)
        rhs[idx] = float(bound)
    objective = np.zeros(count)
    restrictions = [(0, 0)] + [(None, None)] * (size - 1)
    if estimate_slack:
        objective[-1] = 1
        restrictions.append((0, None))
    else:
        b, t = test
        objective[b], objective[t] = sign, -sign
    return linprog(objective, A_ub=coefficients, b_ub=rhs, bounds=restrictions, method="highs")


def exact_parameter(size, edges):
    independent = lp(size, edges)
    assert independent.success
    if closure(size, edges) is not None:
        assert abs(independent.fun) < 1e-8
        return F(0), ()
    cut = F(str(max(0, independent.fun - 1e-6)))
    cycle = negative_cycle(size, edges, cut)
    assert cycle
    radius = -sum(weight for _, _, weight, _ in cycle) / sum(flag for _, _, _, flag in cycle)
    assert abs(float(radius) - independent.fun) < 1e-7
    assert closure(size, edges, radius) is not None
    return radius, cycle


def display(value):
    return "" if value is None else f"{float(value):.6f}"


def realize(distance, nodes, records, slack, *, slope=None):
    """Reconstruct flow locations and nonnegative monotone function values."""
    potentials = [min(row[j] for row in distance if row[j] is not None)
                  for j in range(len(distance))]
    origin = potentials[0]
    for dim, sign in ((0, 1), (1, -1)):
        values = [sign * (potentials[pair[dim]] - origin) for pair in nodes.values()]
        intervals = [data[dim] for data in records.values()]
        assert min(values) >= 0
        if slope is None:
            ranks = {value: rank for rank, value in enumerate(sorted(set(values)))}
            levels = [ranks[value] for value in values]
            spacing = min(
                ((hi - lo) / (2 * (j - i)) for (lo, _), i in zip(intervals, levels, strict=True)
                 for (_, hi), j in zip(intervals, levels, strict=True) if i < j),
                default=F(1),
            )
            assert spacing > 0
        else:
            assert slope > 0
            values.append(F(0))
            intervals.append((F(0), F(0)))
            levels = values
            spacing = 1 / slope
        flow = [
            max([lo] + [a + spacing * (j - i) for (a, _), i
                        in zip(intervals, levels, strict=True) if i < j])
            for (lo, _), j in zip(intervals, levels, strict=True)
        ]
        assert all(lo <= x <= hi for x, (lo, hi) in zip(flow, intervals, strict=True))
        assert all(x < y for x, u in zip(flow, values, strict=True)
                   for y, v in zip(flow, values, strict=True) if u < v)
        if slope is not None:
            assert all(abs(u - v) <= slope * abs(x - y)
                       for x, u in zip(flow, values, strict=True)
                       for y, v in zip(flow, values, strict=True))
    for angle, (b, t) in nodes.items():
        lo, hi = records[angle][-1]
        assert lo - slack <= potentials[b] - potentials[t] <= hi + slack


def shrink(records, factor):
    return {
        angle: tuple(((lo + hi - factor * (hi - lo)) / 2,
                      (lo + hi + factor * (hi - lo)) / 2) for lo, hi in data[:2]) + data[2:]
        for angle, data in records.items()
    }


def precision_boundary(records, centers_need_slack):
    if not centers_need_slack:
        return None
    breaks = {F(0), F(1)}
    for dim in (0, 1):
        for (a, b), (c, d) in combinations((r[dim] for r in records.values()), 2):
            crossing = abs((a + b) - (c + d)) / ((b - a) + (d - c))
            if 0 < crossing < 1:
                breaks.add(crossing)
    ordered = sorted(breaks)

    def feasible(factor):
        adjusted = shrink(records, factor)
        names, _, edges = constraints(adjusted, adjusted)
        return closure(len(names), edges) is not None

    left, right = 0, len(ordered) - 1
    assert not feasible(ordered[left]) and feasible(ordered[right])
    while right - left > 1:
        mid = (left + right) // 2
        if feasible(ordered[mid]):
            right = mid
        else:
            left = mid
    critical = ordered[left]
    assert not feasible(critical) and feasible((critical + ordered[right]) / 2)
    return critical


def predict(records, calibration, angle):
    names, nodes, edges = constraints(records, calibration)
    distance = closure(len(names), edges)
    assert distance is not None
    b, t = nodes[angle]
    lower, upper = -distance[b][t], distance[t][b]
    for sign, endpoint in ((1, lower), (-1, upper)):
        independent = lp(len(names), edges, nodes[angle], sign)
        if endpoint is None:
            assert independent.status == 3
        else:
            assert independent.success and abs(independent.fun * sign - float(endpoint)) < 1e-7
    anchors = [
        " ".join(str(i) for i in calibration if records[angle][dim][1] <= records[i][dim][0])
        for dim in (0, 1)
    ]
    assert (upper is not None) == all(anchors)
    return lower, upper, anchors


def compute():
    parsed = points(get_pdf())
    cap = 2 * F(str(parsed["bare"][0][-1].value))
    layouts, holdout, slopes = [], [], []
    for site, group in parsed.items():
        records = observations(group)
        names, nodes, edges = constraints(records, records, slope=True)
        slope, cycle = exact_parameter(len(names), edges)
        realize(closure(len(names), edges, slope), nodes, records, F(0), slope=slope)
        assert cycle
        slopes.append((site, display(slope), str(slope),
                       " ".join([names[cycle[0][0]]] + [names[j] for _, j, _, _ in cycle])))
        for factor in (F(1), F(1, 2), F(0)):
            adjusted = shrink(records, factor)
            names, nodes, edges = constraints(adjusted, adjusted)
            radius, cycle = exact_parameter(len(names), edges)
            realize(closure(len(names), edges, radius), nodes, adjusted, radius)
            dominant_pairs = sum(
                all(x[1] <= y[0] for x, y in zip(first[:2], second[:2], strict=True))
                and first[-1][0] > second[-1][1]
                for i, first in adjusted.items() for j, second in adjusted.items() if i != j
            )
            path = (" ".join([names[cycle[0][0]]] + [names[j] for _, j, _, _ in cycle])
                    if cycle else "")
            layouts.append((site, factor, len(records), dominant_pairs,
                            display(radius), str(radius), path))
        threshold = precision_boundary(records, radius > 0)
        layouts[-1] += (display(threshold), "" if threshold is None else str(threshold))
        layouts[-2] += ("", "")
        layouts[-3] += ("", "")
        for angle in records:
            if angle <= 60:
                continue
            obs_lo, obs_hi = records[angle][-1]
            empirical = verdict((obs_lo, obs_hi), cap)
            for mode, calibration in (("0 60", (0, 60)),
                                      ("leave one out", tuple(i for i in records if i != angle))):
                relevant = {i: records[i] for i in (*calibration, angle)}
                lower, upper, anchors = predict(relevant, calibration, angle)
                predicted = verdict((lower, float("inf") if upper is None else upper), cap)
                gap = max(F(0), lower - obs_hi, F(0) if upper is None else obs_lo - upper)
                holdout.append((site, angle, mode, display(cap), display(obs_lo), display(obs_hi),
                                display(lower), display(upper), display(gap), empirical, predicted,
                                *anchors))
    assert sum(row[2] for row in layouts if row[1] == 1) == 46
    return layouts, holdout, slopes


def archive(name, header, rows, verify):
    path = HERE / f"valve-monotone-{name}.csv"
    table = [header] + [tuple(map(str, row)) for row in rows]
    if verify:
        with path.open(newline="") as stream:
            assert table == [tuple(row) for row in csv.reader(stream)]
    else:
        with path.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    layouts, holdout, slopes = compute()
    archive("layout", ("layout", "flow_radius_factor", "angles", "dominated_contradictions",
                       "minimum_slack_kpa", "exact_minimum_slack", "certificate_cycle",
                       "critical_flow_factor", "exact_critical_factor"),
            layouts, args.verify)
    archive("holdout", ("layout", "angle", "calibration", "cap_kpa", "measured_low_kpa", "measured_high_kpa",
                        "predicted_low_kpa", "predicted_high_kpa", "gap_kpa", "measured_verdict",
                        "predicted_verdict", "branch_upper_anchors", "total_upper_anchors"),
            holdout, args.verify)
    archive("slope", ("layout", "min_common_slope_kpa_per_lpm", "exact_minimum",
                      "certificate_cycle"), slopes, args.verify)
    print(f"Checked {len(layouts)} layouts/precision settings, {len(holdout)} predictions, and {len(slopes)} slope bounds.")
