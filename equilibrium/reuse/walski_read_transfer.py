"""Choose and calibrate a tap before inspecting combined-closure terminal heads."""

import argparse
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from walski_valves import CAPS, HELD, RADIUS, SINGLE, archive, floor_verdict
from walski_valves import label, printable, read_heads, source_pdf


CALIBRATE = (0, *SINGLE)
METHODS = ("monotone", "loss_band", "local_head")


def interval(center):
    return center - RADIUS, center + RADIUS


def observed(heads, mask, location, terminal):
    return interval(heads[mask][location]), interval(heads[mask][terminal])


def order_edges(rows):
    return [(i, j) for i, (x, _) in enumerate(rows)
            for j, (y, _) in enumerate(rows) if i != j and x[1] <= y[0]]


def monotone_compatible(calibration):
    return all(calibration[i][1][0] <= calibration[j][1][1]
               for i, j in order_edges(calibration))


def transfer_bounds(calibration, read, method):
    if method == "local_head":
        return read
    if method == "loss_band":
        min_drop = min(x[0] - y[1] for x, y in calibration)
        max_drop = max(x[1] - y[0] for x, y in calibration)
        return read[0] - max_drop, read[1] - min_drop
    if not monotone_compatible(calibration):
        return None, None
    lower = max((y[0] for x, y in calibration if x[1] <= read[0]), default=None)
    upper = min((y[1] for x, y in calibration if read[1] <= x[0]), default=None)
    return lower, upper


def check_projection(calibration, read, prediction):
    """Independently check the head interval by linear optimization."""
    rows = [*calibration, (read, (None, None))]
    mat = []
    for i, j in order_edges(rows):
        lhs = np.zeros(len(rows))
        lhs[i], lhs[j] = 1, -1
        mat.append(lhs)
    for sign, value in zip((1, -1), prediction, strict=True):
        obj = np.zeros(len(rows))
        obj[-1] = sign
        fit = linprog(obj, A_ub=mat or None, b_ub=np.zeros(len(mat)) if mat else None,
                      bounds=[y for _, y in rows], method="highs")
        if monotone_compatible(calibration):
            if value is None:
                assert fit.status == 3
            else:
                assert fit.success and abs(sign * fit.fun - float(value)) < 1e-10
        else:
            assert fit.status == 2


def classify(bounds, floor):
    low, high = bounds
    if low is not None and low >= floor:
        return "pass"
    if high is not None and high < floor:
        return "reject"
    return "unresolved"


def outcome(observation, prediction):
    if observation == "unresolved":
        return "truth_unresolved"
    if prediction == observation:
        return "correct"
    if prediction == "unresolved":
        return "unresolved"
    return "wrong"


def calibrate(calibration_rows, candidates):
    selections = []
    winning = {}
    for method in METHODS:
        rankings = []
        for x in candidates:
            rows = calibration_rows[x]
            counts = Counter()
            for i, (read, target) in enumerate(rows):
                fitted = rows[:i] + rows[i + 1:]
                result = transfer_bounds(fitted, read, method)
                for floor in CAPS:
                    counts[outcome(classify(target, floor), classify(result, floor))] += 1
            rankings.append((-counts["wrong"], counts["correct"], x))
            selections.append(dict(method=method, position_m=printable(x),
                                   correct=counts["correct"], wrong=counts["wrong"],
                                   unresolved=counts["unresolved"]))
        winning[method] = max(rankings)[-1]
    for row in selections:
        row["selected"] = int(row["position_m"] == printable(winning[row["method"]]))
    return selections, winning


def validate(heads, terminal, calibration, winning, nearest):
    rows = []
    for choice, positions in (("selected", winning), ("nearest", dict.fromkeys(METHODS, nearest))):
        for method, x in positions.items():
            anchors = calibration[x]
            for mask in HELD:
                read = interval(heads[mask][x])
                lower, upper = transfer_bounds(anchors, read, method)
                if method == "monotone":
                    check_projection(anchors, read, (lower, upper))
                for cap in CAPS:
                    actual = floor_verdict(heads[mask][terminal], RADIUS, cap)
                    predicted = classify((lower, upper), cap)
                    rows.append(dict(choice=choice, method=method, position_m=printable(x),
                                     mask=label(mask), floor_m=str(cap), observed=actual,
                                     predicted=predicted,
                                     pred_lower_m="" if lower is None else printable(lower),
                                     pred_upper_m="" if upper is None else printable(upper)))
    return rows


def score_anchors(readings, calibration, reported, upstream=None):
    if upstream is None:
        upstream = readings
    rows = calibration + [readings[mask] for mask in reported if mask in upstream]
    counts, remaining = Counter(), []
    for mask, (read, target) in readings.items():
        if mask in reported:
            bounds = target
        elif mask in upstream:
            bounds = transfer_bounds(rows, read, "monotone")
            check_projection(rows, read, bounds)
        else:
            bounds = None, None
        labels = [classify(bounds, cap) for cap in CAPS]
        counts.update(outcome(classify(target, cap), predicted)
                      for cap, predicted in zip(CAPS, labels, strict=True))
        if mask not in reported and "unresolved" in labels:
            remaining.append(mask)
    return counts, remaining, monotone_compatible(rows)


def active_replay(heads, location, calibration, readings):
    reported = []
    trace = []
    while True:
        counts, remaining, fitted = score_anchors(readings, calibration[location], reported)
        chosen = None
        if remaining:
            remaining.sort(key=lambda j: (heads[j][location], j))
            chosen = remaining[(len(remaining) - 1) // 2]
        trace.append(dict(position_m=printable(location), upstream_reads=len(HELD),
                          terminal_reads=len(reported), correct_decisions=counts["correct"],
                          wrong_decisions=counts["wrong"], unresolved=counts["unresolved"],
                          fit=int(fitted), next_mask="" if chosen is None else label(chosen)))
        if chosen is None:
            return trace
        reported.append(chosen)


def every_subset(readings, calibration):
    for size in range(len(readings) + 1):
        for reported in combinations(readings, size):
            counts, _, fits = score_anchors(readings, calibration, reported)
            yield dict(terminal_reads=size, masks="+".join(map(label, reported)),
                       correct=counts["correct"], wrong=counts["wrong"], unresolved=counts["unresolved"],
                       fit=int(fits))


def joint_budgets(readings, calibration):
    for upstream_size in range(len(readings) + 1):
        for terminal_size in range(len(readings) + 1):
            best = None
            for upstream in combinations(readings, upstream_size):
                for reported in combinations(readings, terminal_size):
                    counts, _, fits = score_anchors(readings, calibration, reported, upstream)
                    if fits and not counts["wrong"]:
                        proposal = counts["correct"], upstream, reported
                        if best is None or proposal[0] > best[0]:
                            best = proposal
            assert best is not None
            correct, upstream, reported = best
            yield dict(upstream_reads=upstream_size, terminal_reads=terminal_size, correct=correct,
                       upstream_masks="+".join(map(label, upstream)),
                       terminal_masks="+".join(map(label, reported)))


def continuous_floors(heads, terminal, calibration, winning):
    for method, site in winning.items():
        for mask in HELD:
            read, (actual_low, actual_high) = observed(heads, mask, site, terminal)
            low, high = transfer_bounds(calibration[site], read, method)
            # On (actual_low, actual_high] the terminal box cannot settle the floor.
            unsettled_pass = min(low, actual_high) if low is not None else None
            unsettled_reject = max(high, actual_low) if high is not None else None
            for error, start, stop in (("false_pass", actual_high, low),
                                       ("false_reject", high, actual_low),
                                       ("pass_truth_unresolved", actual_low, unsettled_pass),
                                       ("reject_truth_unresolved", unsettled_reject, actual_high)):
                viable = start is not None and stop is not None and start < stop
                yield dict(method=method, mask=label(mask), error=error,
                           floor_low_open_m=printable(start) if viable else "",
                           floor_high_closed_m=printable(stop) if viable else "",
                           length_m=printable(stop - start) if viable else "0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    sites, heads = read_heads(source_pdf())
    terminal, monitors = sites[-1], sites[1:-1]
    calibration = {x: [observed(heads, mask, x, terminal) for mask in CALIBRATE]
                   for x in monitors}
    rankings, chosen = calibrate(calibration, monitors)
    predictions = validate(heads, terminal, calibration, chosen, monitors[-1])
    location = chosen["monotone"]
    readings = {mask: observed(heads, mask, location, terminal) for mask in HELD}
    trace = active_replay(heads, location, calibration, readings)
    subsets = list(every_subset(readings, calibration[location]))
    joint = list(joint_budgets(readings, calibration[location]))
    floor_errors = list(continuous_floors(heads, terminal, calibration, chosen))
    archive("transfer-selection", rankings, args.verify)
    archive("transfer-holdout", predictions, args.verify)
    archive("transfer-active", trace, args.verify)
    archive("transfer-subsets", subsets, args.verify)
    archive("transfer-joint", joint, args.verify)
    archive("transfer-floor-errors", floor_errors, args.verify)
    minimum = min(r["terminal_reads"] for r in subsets if r["correct"] == len(HELD) * len(CAPS))
    print(f"Checked {len(predictions)} predictions, {len(subsets)} terminal-read subsets, "
          f"{len(joint)} joint budgets, and {len(floor_errors)} floor intervals.")
    print(f"Full coverage with {len(trace) - 1} added reads, minimum {minimum} in the archived enumeration.")
