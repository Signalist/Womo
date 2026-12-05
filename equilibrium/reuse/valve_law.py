"""Replay a model-discriminating valve read on two published water circuits."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from saigup_inlet import ROOT
from saigup_layout_transfer import write_rows

SOURCE = {
    "cooksey.jpg": (
        "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/79c6/2857932/c6917eb7c9d5/nihms192464f4.jpg",
        "a40c2e4b6cdfbabea6ed668cc6fcb940ef4e4800463aec7544c7228c555eda58"),
    "zhou.png": (
        "https://mdpi-res.com/micromachines/micromachines-12-01016/article_deploy/html/images/micromachines-12-01016-g005.png",
        "f6df9639981f73f5e77ddbd7b8514eee963e1472e469f1f674cb263d6a1508de"),
}
COOKSEY_X = {15: 162, 11: 173, 8: 188, 4: 223, 3: 250, 2: 285, 1: 348, 0: 501}
CORE = (0, 1, 2, 4, 8)
MODELS = ("throughput", "reciprocal")
SCENARIOS = {"pixels": (2, 0., False), "double-pixels": (4, 0., False),
             "2-percent": (2, .02, False), "5-percent": (2, .05, False), "displayed": (2, 0., True)}


def images(directory):
    arrays = []
    for filename, (_, digest) in SOURCE.items():
        path = directory / filename
        assert sha256(path.read_bytes()).hexdigest() == digest
        with Image.open(path) as source:
            arrays.append(np.asarray(source.convert("RGB"), dtype=np.int16))
    return arrays


def cooksey(raw):
    # Native x locations are read from the printed setting labels, in R4-to-R1 order.
    for code, x in COOKSEY_X.items():
        r, g, b = raw[534:790, x-3:x+4].transpose(2, 0, 1)
        color = {
            .5: (g-r>43) & (g-b>20),
            1.: (r-g>43) & (b-g>35) & (abs(b-r)<35),
            2.: (r-g>75) & (r-b>75),
            3.: (b-r>34) & (b-g>23),
        }
        for pressure, mask in color.items():
            count = mask.sum(axis=1)
            y = np.flatnonzero(count >= max(4, count.max()-1)) + 534
            if len(y):
                assert y[-1]-y[0] <= 9
                yield "Cooksey", pressure, code, code, x, float(y.mean()), "", ""
    # Axis calibration uses the 0 and 75 μL/min ticks in native coordinates.


def zhou(raw):
    x0 = 1442
    color = raw[:837, x0:2353]
    r, g, b = color.transpose(2, 0, 1)
    blue = (b>100) & (b-r>100) & (b-g>95)
    masks = find_objects(label(blue)[0])
    markers = sorted(((x.start+x.stop-1)/2+x0, (y.start+y.stop-1)/2)
                     for y, x in masks if y.stop-y.start > 12 and x.stop-x.start > 12)
    assert len(markers) == 16
    assert np.all((np.diff([x for x, _ in markers]) > 49) & (np.diff([x for x, _ in markers]) < 57))
    for original, (x, y) in enumerate(markers):
        r, g, b = raw[116:808, round(x)-13:round(x)+14].transpose(2, 0, 1)
        bars = (r<170) & (g<170) & (b-r>8)
        hit = np.flatnonzero(bars.sum(axis=1) >= 5) + 116
        assert len(hit) and hit[0] <= y <= hit[-1]
        yield "Zhou", 0., 15-original, original, x, y, int(hit[0]), int(hit[-1])


AXES = {"Cooksey": (590, 791, 75), "Zhou": (102, 841, 3600)}


def value(group, y):
    top, bottom, high = AXES[group]
    return high*(bottom-y)/(bottom-top)


def measured_box(row, pixel_error, relative_error, include_bars):
    group, _, _, _, _, y, yt, yb = row
    top, bottom, high = AXES[group]
    if include_bars and yt != "":
        low_y, high_y = min(yt, y), max(yb, y)
    else:
        low_y = high_y = y
    lo = high*(bottom-high_y-2*pixel_error)/(bottom-top)
    hi = high*(bottom-low_y+2*pixel_error)/(bottom-top)
    if include_bars and group == "Cooksey":
        lo, hi = lo-3., hi+3.
    return max(0., lo*(1-relative_error)), hi*(1+relative_error)


def predict(readings, mask, model):
    singles = [readings[i] for i in CORE[1:] if i & mask]
    c = 1-len(singles)
    q0lo, q0hi = readings[0]
    if model == "throughput":
        return sum(x[0] for x in singles) + c*q0hi, sum(x[1] for x in singles) + c*q0lo
    # A zero lower flow bound corresponds to an unbounded upper reciprocal.
    assert q0lo > 0 and all(x[1] > 0 for x in singles)
    rlow = sum(1/x[1] for x in singles) + c/q0lo
    rhigh = sum(1/x[0] if x[0] else np.inf for x in singles) + c/q0hi
    if rhigh <= 0:
        return -np.inf, -np.inf
    return 1/rhigh, np.inf if rlow <= 0 else 1/rlow


def separates(a, b):
    return max(a[0]-b[1], b[0]-a[1])


def read_rows(directory):
    a, b = images(directory)
    panels = defaultdict(dict)
    rows = [*cooksey(a), *zhou(b)]
    for row in rows:
        device, pressure, mask, *_ = row
        assert mask not in panels[device, pressure]
        panels[device, pressure][mask] = row
    assert sorted(map(len, panels.values())) == [3, 8, 8, 8, 16]
    return panels, rows


def lock(directory, out):
    panels, rows = read_rows(directory)
    write_rows(out / "valve-law-markers.csv",
               "device pressure_psi removed_mask plotted_code x y bar_top bar_bottom", rows)
    frozen = []
    for (device, pressure), panel in sorted(panels.items()):
        if not set(CORE) <= panel.keys():
            continue
        pairs = [mask for mask in sorted(panel) if mask.bit_count() == 2]
        compound = sorted(set(panel)-set(CORE))
        known = "reciprocal" if device == "Cooksey" else "throughput"
        point_readings = {i: (value(device, panel[i][5]),)*2 for i in CORE}
        points = {k: {m: predict(point_readings, m, k)[0] for m in compound} for k in MODELS}
        for scenario, spec in SCENARIOS.items():
            boxes = {i: measured_box(panel[i], *spec) for i in CORE}
            predictions = {k: {m: predict(boxes, m, k) for m in compound} for k in MODELS}
            possible = [k for k in MODELS if all(interval[1] >= 0 for interval in predictions[k].values())]
            adaptive = max(pairs, key=lambda m: (separates(*(predictions[k][m] for k in MODELS)), -m))
            frozen.append((device, pressure, scenario, known, possible, adaptive, min(pairs), predictions, points))
    (out / "valve-law-lock.json").write_text(json.dumps(frozen, separators=(",", ":")) + "\n")


def verdict(interval, cutoff):
    lo, hi = interval
    return 1 if lo >= cutoff else -1 if hi < cutoff else 0


def score(directory, out):
    panels, _ = read_rows(directory)
    locks = json.loads((out / "valve-law-lock.json").read_text())
    rows, summary, transfer = [], [], []
    for device, pressure, scenario, known, possible, picked, fixed, values, points in locks:
        panel = panels[device, pressure]
        spec = SCENARIOS[scenario]
        center = value(device, panel[0][5])
        boxes = {i: measured_box(row, *spec) for i, row in panel.items()}
        rows_key = device, pressure, scenario
        for probe_rule, probe in (("chosen", picked), ("fixed", fixed)):
            observed = boxes[probe]
            retained = [k for k in possible if separates(observed, values[k][str(probe)]) <= 0]
            test = sorted(set(panel) - {*CORE, picked, fixed})
            for method in (*MODELS, "known", "both", "after-probe"):
                surviving = {"known": [known], "both": possible, "after-probe": retained}.get(method, [method])
                counts = Counter()
                errors, relative = [], []
                for mask in test:
                    lows = [values[k][str(mask)][0] for k in surviving]
                    highs = [values[k][str(mask)][1] for k in surviving]
                    estimate = min(lows, default=-np.inf), max(highs, default=np.inf)
                    measured = value(device, panel[mask][5])
                    if len(surviving) == 1:
                        forecast = points[surviving[0]][str(mask)]
                        errors.append(abs(forecast-measured)/center)
                        relative.append(abs(forecast-measured)/measured)
                    for fraction in (.25, .5, .75):
                        truth = verdict(boxes[mask], fraction*center)
                        model = verdict(estimate, fraction*center)
                        status = ("unclear" if not truth else "undecided" if not model else
                                  "correct" if model == truth else "wrong")
                        counts[status] += 1
                        rows.append((*rows_key, probe_rule, probe, method, mask, fraction,
                                     *boxes[mask], *estimate, truth, model, status))
                summary.append((*rows_key, probe_rule, probe, method, "|".join(surviving),
                                len(test), *(counts[k] for k in ("correct", "wrong", "undecided", "unclear")),
                                np.mean(errors) if errors else "", np.mean(relative) if relative else ""))
        if scenario == "pixels" and device == "Cooksey" and pressure in (1., 3.):
            reference = panels[device, 2.]
            base = {i: (value(device, reference[i][5]),)*2 for i in CORE}
            for mask in sorted((set(reference) & set(panel)) - set(CORE)):
                forecast = predict(base, mask, "reciprocal")[0] * pressure / 2.
                measured = value(device, panel[mask][5])
                transfer.append((pressure, mask, measured, forecast, abs(forecast-measured)/measured))
    write_rows(out / "valve-law-holdout.csv", "device pressure_psi stress probe_rule probe method mask "
               "threshold_fraction measured_lo measured_hi predicted_lo predicted_hi truth prediction status", rows)
    write_rows(out / "valve-law-summary.csv", "device pressure_psi stress probe_rule probe method "
               "retained test_states correct wrong undecided unclear mean_abs_over_base mean_abs_relative", summary)
    write_rows(out / "valve-law-pressure-transfer.csv", "pressure_psi mask measured estimate relative_error", transfer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lock", "score"))
    parser.add_argument("images", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    {"lock": lock, "score": score}[args.mode](args.images, args.output)
