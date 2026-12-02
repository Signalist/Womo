"""Verify held-out valve combinations against original physical head markers."""

import argparse
import csv
import re
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, pairwise, product
from pathlib import Path
from subprocess import check_output, run
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from xml.etree import ElementTree as ET


HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / ".cache" / "walski-2006"
SOURCE = "https://www.uky.edu/WDST/PDFs/%5B45%5D%20Calibrating%20WDS%20with%20Fire%20Flow%20Tests.pdf"
DIGEST = "ee805e34b82e7922400b602d735a0bbeb5263b8a670d28e9afbc29ec530e86fa"
RADIUS = F(11, 1000)
CAPS = tuple(F(n, 5) for n in (8, 9, 10, 11))
SINGLE = (1, 2, 4)
HELD = (3, 5, 6, 7)
# Fill colors of the square symbols, as identified by the Figure 8 legend.
COLORS = {
    "rgb(0%, 0%, 50.196838%)": 0,
    "rgb(19.999695%, 39.607239%, 100%)": 1,
    "rgb(0%, 50.196838%, 0%)": 2,
    "rgb(100%, 39.607239%, 0%)": 3,
    "rgb(50.196838%, 0%, 50.196838%)": 4,
    "rgb(50.196838%, 0%, 0%)": 5,
    "rgb(100%, 0%, 0%)": 6,
    "rgb(19.999695%, 80.000305%, 80.000305%)": 7,
}
POINT = r"[ML] (-?\d+(?:\.\d+)?) (-?\d+(?:\.\d+)?)"
TRANSFORM = "matrix(1, 0, 0, -1, 0, 792)"
TAG = "{http://www.w3.org/2000/svg}path"


def source_pdf():
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "wdst.pdf"
    if not path.exists():
        with urlopen(SOURCE, timeout=60) as stream:
            content = stream.read(40_000_001)
        assert sha256(content).hexdigest() == DIGEST
        path.write_bytes(content)
    assert sha256(path.read_bytes()).hexdigest() == DIGEST
    return path


def points(path):
    return [tuple(map(F, values)) for values in re.findall(POINT, path.attrib["d"])]


def read_heads(pdf):
    with TemporaryDirectory(dir=CACHE) as temp:
        svg = Path(temp) / "figure.svg"
        run(["pdftocairo", "-svg", "-f", "57", "-l", "57", pdf, svg], check=True)
        root = ET.parse(svg).getroot()
    paths = list(root.iter(TAG))
    axis, = (p for p in paths if p.get("stroke") == "rgb(0%, 0%, 0%)"
             and len(points(p)) == 40)
    coordinates = points(axis)
    x0, ymax = coordinates[0]
    xcheck, ymin = coordinates[1]
    assert xcheck == x0
    xmax = max(x for x, y in coordinates if y == ymin)
    heads = {mask: {} for mask in COLORS.values()}
    legend = set()
    for path in paths:
        color = path.get("fill")
        if color not in COLORS:
            continue
        coords = points(path)
        assert len(coords) == 5 and coords[0] == coords[-1]
        xs, ys = [sorted(set(values)) for values in zip(*coords)]
        assert len(xs) == len(ys) == 2
        assert all(F(37, 10) < values[1] - values[0] < 4 for values in (xs, ys))
        x, y = sum(xs) / 2, sum(ys) / 2
        mask = COLORS[color]
        if path.get("transform") != TRANSFORM:
            assert path.get("transform") is None and x < 130
            y = F(root.get("height")) - y
        if x > 210 and y > 660:
            legend.add(mask)
            continue
        assert ymin < y < ymax
        location = max(F(0), F(18) * (x - x0) / (xmax - x0))
        assert location not in heads[mask]
        heads[mask][location] = F(6, 5) + F(7, 5) * (y - ymin) / (ymax - ymin)
    assert legend == set(range(8))
    positions = tuple(sorted(heads[0]))
    assert len(positions) == 6 and positions[0] == 0
    assert all(set(row) == set(positions) for row in heads.values())
    return positions, heads


def read_flows(pdf):
    text = check_output(["pdftotext", "-layout", "-f", "58", "-l", "58", pdf, "-"], text=True)
    raw = re.findall(r"^\s*(Monitor (?:2|5|6|9|10)|Total Flow)\s+([0-9. ]+)$", text, re.M)
    flow = {}
    for name, line in raw:
        numbers = list(map(F, line.split()))
        assert len(numbers) == 8
        flow[name] = (numbers[0], numbers[4])  # columns marked Lab
    totals = flow.pop("Total Flow")
    assert len(flow) == 5 and totals == (F("1.51"), F("1.14"))
    assert tuple(sum(values) for values in zip(*flow.values())) == totals
    return dict(**flow, total=totals)


def printable(value):
    return f"{float(value):.8f}"


def label(mask):
    return "".join("C" if mask & val else "O" for val in SINGLE)


def floor_verdict(head, radius, floor):
    if head - radius >= floor:
        return "pass"
    if head + radius < floor:
        return "reject"
    return "unresolved"


def stats(positions, heads):
    forecasts, effects = [], []
    for x in positions[1:]:
        observed = {mask: heads[mask][x] for mask in range(8)}
        for mask in HELD:
            k = mask.bit_count()
            truth = observed[mask]
            count = (1 - k) * observed[0] + F(k, 3) * sum(observed[j] for j in SINGLE)
            additive = (1 - k) * observed[0] + sum(observed[j] for j in SINGLE if mask & j)
            uncertainty = RADIUS * (2 * k - 1)
            for method, estimate in (("count", count), ("location_additive", additive)):
                gap = max(F(0), abs(estimate - truth) - uncertainty - RADIUS)
                for floor in CAPS:
                    forecasts.append(dict(position_m=printable(x), mask=label(mask),
                                          model=method, floor_m=str(floor),
                                          observed_m=printable(truth), predicted_m=printable(estimate),
                                          predictive_radius_m=printable(uncertainty),
                                          head_interval_gap_m=printable(gap),
                                          observed=floor_verdict(truth, RADIUS, floor),
                                          predicted=floor_verdict(estimate, uncertainty, floor)))
            subsets = [j for j in range(8) if j & mask == j]
            weights = {j: (-1)**(k - j.bit_count()) for j in subsets}
            for kind, source, radius in (("head", observed, RADIUS),
                                         ("loss", {j: heads[j][0] - val for j, val
                                                   in observed.items()}, 2 * RADIUS)):
                effect = sum(weights[j] * source[j] for j in subsets)
                spread = radius * len(subsets)
                # Check the same extrema by independent endpoint enumeration.
                extremes = [sum(weights[j] * (source[j] + sign * radius)
                                for j, sign in zip(subsets, signs, strict=True))
                            for signs in product((-1, 1), repeat=len(subsets))]
                assert (min(extremes), max(extremes)) == (effect - spread, effect + spread)
                effects.append(dict(position_m=printable(x), mask=label(mask), quantity=kind,
                                    interaction_m=printable(effect), radius_m=printable(spread),
                                    gap_to_additivity_m=printable(max(F(0), abs(effect) - spread))))
    return forecasts, effects


def readout(positions, heads, radius, labels):
    monitors = positions[1:-1]
    settings = tuple(range(8))
    full = (1 << len(settings)) - 1
    impossible = len(monitors) + 1
    cases = []
    for x in monitors:
        endpoints = sorted({heads[j][x] + sign * radius
                            for j in settings for sign in (-1, 1)})
        samples = set(endpoints) | {(a + b) / 2 for a, b in pairwise(endpoints)}
        compatible = {sum(1 << j for j in settings if abs(heads[j][x] - y) <= radius)
                      for y in samples}
        cases.append(compatible - {0})

    pairs = [(i, j) for i, j in combinations(settings, 2) if labels[i] != labels[j]]
    fixed = None
    for k in range(len(monitors) + 1):
        for group in combinations(monitors, k):
            if all(any(abs(heads[i][x] - heads[j][x]) > 2 * radius for x in group)
                   for i, j in pairs):
                fixed = group
                break
        if fixed is not None:
            break

    @lru_cache(maxsize=None)
    def solve(states, available):
        if len({labels[j] for j in settings if states >> j & 1}) <= 1:
            return 0, None
        opt, chosen = impossible, None
        for k, replies in enumerate(cases):
            if available >> k & 1:
                subcases = {states & reply for reply in replies} - {0}
                worst = max(solve(group, available ^ (1 << k))[0] for group in subcases) + 1
                if worst < opt:
                    opt, chosen = worst, k
        return opt, chosen

    depth, start = solve(full, (1 << len(monitors)) - 1)
    assert (depth == impossible) == (fixed is None)
    assert fixed is None or depth <= len(fixed)
    indeterminate = next(((i, j) for i, j in pairs
                          if all(abs(heads[i][x] - heads[j][x]) <= 2 * radius for x in monitors)),
                         None)
    assert (fixed is None) == (indeterminate is not None)
    limits = [min(abs(heads[i][x] - heads[j][x]) / 2 for i, j in pairs)
              for x in monitors] if pairs else []
    best = max(limits) if limits else None
    assert not pairs or (fixed is not None and len(fixed) == 1) == (best > radius)
    return dict(fixed="impossible" if fixed is None else len(fixed),
                adaptive="impossible" if depth == impossible else depth,
                fixed_positions_m="" if fixed is None else " ".join(map(printable, fixed)),
                first_adaptive_position_m="" if start is None else printable(monitors[start]),
                witness_pair="" if indeterminate is None else " ".join(map(label, indeterminate)),
                one_read_radius_limit_m="" if best is None else printable(best),
                best_margin_position_m="" if best is None else printable(monitors[limits.index(best)]))


def readout_panel(positions, heads):
    rows = []
    terminal = positions[-1]
    for width in (F(1, 2), F(1), F(2)):
        radius = width * RADIUS
        terminal_labels = [[floor_verdict(heads[j][terminal], radius, floor)
                            for j in range(8)] for floor in CAPS]
        case_labels = [("identify", list(range(8))), ("all", list(zip(*terminal_labels)))]
        case_labels.extend((str(floor), labels) for floor, labels in zip(CAPS, terminal_labels))
        for task, labels in case_labels:
            rows.append(dict(radius_m=printable(radius), floor_m=task,
                             pass_states=labels.count("pass"), reject_states=labels.count("reject"),
                             unknown_states=labels.count("unresolved"),
                             **readout(positions, heads, radius, labels)))
    return rows


def archive(name, rows, verify):
    path = HERE / f"walski-valves-{name}.csv"
    if verify:
        with path.open(newline="") as stream:
            assert [{k: str(v) for k, v in row.items()} for row in rows] == list(csv.DictReader(stream))
    else:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    pdf = source_pdf()
    sites, heads = read_heads(pdf)
    flows = read_flows(pdf)
    observations = [dict(position_m=printable(x), mask=label(j), head_m=printable(heads[j][x]),
                         radius_m=printable(RADIUS))
                    for x in sites for j in range(8)]
    forecasts, effects = stats(sites, heads)
    archive("measurements", observations, args.verify)
    archive("holdout", forecasts, args.verify)
    archive("interactions", effects, args.verify)
    archive("reads", readout_panel(sites, heads), args.verify)
    archive("flow", [dict(outlet=k, all_open_lps=str(a), all_closed_lps=str(b))
                     for k, (a, b) in flows.items()], args.verify)
    print(f"Verified {len(observations)} physical head measurements and {len(forecasts)} predictions.")
