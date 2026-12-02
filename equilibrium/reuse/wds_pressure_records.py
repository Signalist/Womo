"""Replay finite-archive pressure ambiguities on four real water-network records."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from subprocess import check_output
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from saigup_inlet import ROOT
from saigup_layout_transfer import write_rows


URL = "https://zenodo.org/records/17547955/files/WDSEventDB.zip?download=1"
DIGEST = "d1452c4a311f2c3132ddda1b78caab4c782f5c658553c5e32266cee230db459c"
CACHE = ROOT.parents[1] / ".cache" / "wds-eventdb-17547955" / "WDSEventDB.zip"
NAMESPACE = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
CLEAN = "WDSEventDB/Clean/CleanData.xlsx"
LEAKS = tuple(f"WDSEventDB/Leakage/LeakEvent{i}.xlsx" for i in (1, 2, 3))
COLUMNS = (
    "Pressure 1 Out",
    "Pressure 2 Out",
    "Pressure 3 In",
    "Pressure 4 In",
    "Water Flow 1",
    "Water Flow 2",
    "Water Flow 3",
    "Water Flow 4",
    "VFD 1",
    "VFD 2",
    "VFD 3",
    "VFD 4-1",
    "VFD 4-2",
    "Analog Valve 1",
    "Analog Valve 2",
    "Labels",
)
SINGLE = tuple(((i,),) for i in range(4))
TWO = tuple(((i,), (j,)) for i, j in combinations(range(4), 2))
PAIRS = tuple(((0, i), tuple(j for j in range(1, 4) if i != j)) for i in range(1, 4))
ALL = ((0, 1, 2, 3),)


@dataclass
class Windows:
    start: np.ndarray
    values: np.ndarray

    def features(self, groups):
        if not groups:
            return np.empty((len(self.start), 0))
        return np.median(
            np.stack([self.values[:, :, np.array(g) + 4].sum(axis=-1) for g in groups], axis=2), axis=1
        )

    def pressure(self):
        return np.quantile(self.values[:, :, 0], (0.05, 0.95), axis=1).T

    def labels(self):
        return self.values[:, 0, -1].astype(int)


def archive(path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = check_output(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--max-time",
                "25",
                "--max-filesize",
                "3000000",
                URL,
            ]
        )
        assert sha256(data).hexdigest() == DIGEST
        path.write_bytes(data)
    assert sha256(path.read_bytes()).hexdigest() == DIGEST
    return ZipFile(path)


def read_member(z, member):
    tag = lambda name: f"{{{NAMESPACE}}}{name}"
    with ZipFile(BytesIO(z.read(member))) as book:
        strings = ["".join(x.itertext()) for x in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for record in sheet.find(tag("sheetData")):
        fields = []
        for cell in record:
            value = cell.findtext(tag("v"))
            assert value is not None and cell.attrib["r"].rstrip("0123456789") == chr(65 + len(fields))
            fields.append(strings[int(value)] if cell.attrib.get("t") == "s" else float(value))
        assert len(fields) == len(COLUMNS)
        rows.append(fields)
    assert tuple(rows[0]) == COLUMNS
    values = np.array(rows[1:])
    assert values.shape[1] == 16 and np.isfinite(values).all()
    assert set(values[:, -1]) <= {0, 1}
    return values


def windows(values, length=20):
    boundaries = np.r_[0, np.flatnonzero(np.diff(values[:, -1])) + 1, len(values)]
    starts = np.array(
        [i for a, b in zip(boundaries, boundaries[1:]) for i in range(a, b - length + 1, length)]
    )
    segments = values[starts[:, None] + np.arange(length)]
    assert (segments[:, :, -1] == segments[:, [0], -1]).all()
    return Windows(starts, segments)


def opposite(box, cap, error):
    safe = box[:, 1] + error < cap
    exceed = box[:, 0] - error > cap
    return (safe[:, None] & exceed[None, :]) | (exceed[:, None] & safe[None, :]), int(
        (safe | exceed).sum()
    )


def matching(low, high):
    return ((low[:, None, :] <= high[None, :, :]) & (high[:, None, :] >= low[None, :, :])).all(axis=-1)


def boxes(win, flows, tolerance, controls):
    low, high = flows - tolerance * np.abs(flows), flows + tolerance * np.abs(flows)
    if controls:
        command = np.median(win.values[:, :, 8:15], axis=1)
        allowance = np.array([1.0] * 5 + [0.5] * 2)
        low = np.column_stack((low, command - allowance))
        high = np.column_stack((high, command + allowance))
    return low, high


def selected(dev, calibration):
    cuts = np.quantile(np.median(dev.values[:, :, 0], axis=1), (0.25, 0.5, 0.75))
    differing, _ = opposite(calibration.pressure(), cuts[1], 0)
    layouts = {}
    costs = []
    for name, choices in (("single", SINGLE), ("two-direct", TWO), ("two-pair", PAIRS)):
        ranking = []
        for ids in choices:
            same = matching(*boxes(calibration, calibration.features(ids), 0.01, False))
            ambiguity = (same & differing).any(axis=1).sum()
            costs.append((name, encode(ids), int(ambiguity)))
            ranking.append((ambiguity, ids))
        layouts[name] = min(ranking)[1]
    layouts.update({"none": (), "sum": ALL, "all-direct": tuple((i,) for i in range(4))})
    return cuts, layouts, costs


def encode(layout):
    return "|".join("-".join(str(i + 1) for i in group) for group in layout)


def evaluate(name, win, caps, layouts):
    pressures = win.pressure()
    modes = win.labels()
    cross_mode = modes[:, None] != modes
    rows, witness, details = [], [], []
    for method, groups in layouts.items():
        features = win.features(groups)
        for control in (False, True):
            for tolerance in (0.005, 0.01, 0.02):
                low, high = boxes(win, features, tolerance, control)
                same = matching(low, high)
                for c, cap in enumerate(caps):
                    for extra in (0, 0.05, 0.10):
                        differing, n = opposite(pressures, cap, extra)
                        joint = same & differing
                        conflicting = joint.any(axis=1)
                        mode_joint = joint & cross_mode
                        rows.append(
                            (
                                name,
                                method,
                                encode(groups),
                                int(control),
                                tolerance,
                                c,
                                cap,
                                extra,
                                len(pressures),
                                n,
                                int(conflicting.sum()),
                                int(mode_joint.any(axis=1).sum()),
                            )
                        )
                        if c == 1 and extra == 0 and tolerance == 0.01:
                            for index, (p, ambiguous) in enumerate(
                                zip(pressures, conflicting, strict=True)
                            ):
                                details.append(
                                    (
                                        name,
                                        method,
                                        int(control),
                                        int(win.start[index]) + 1,
                                        modes[index],
                                        *p,
                                        int(ambiguous),
                                    )
                                )
                        if c != 1 or tolerance != 0.01 or extra != 0:
                            continue
                        for kind, candidates in (("any", joint), ("cross-mode", mode_joint)):
                            choices = np.argwhere(np.triu(candidates, k=1))
                            if not len(choices):
                                continue
                            a, b = choices.T
                            separation = np.maximum(
                                pressures[a, 0] - pressures[b, 1], pressures[b, 0] - pressures[a, 1]
                            )
                            i, j = choices[np.argmax(separation)]
                            begin, end = np.maximum(low[i], low[j]), np.minimum(high[i], high[j])
                            assert (begin <= end).all()
                            witness.append(
                                (
                                    name,
                                    method,
                                    int(control),
                                    kind,
                                    int(win.start[i]) + 1,
                                    int(win.start[j]) + 1,
                                    modes[i],
                                    modes[j],
                                    *pressures[i],
                                    *pressures[j],
                                    format(separation.max(), ".12g"),
                                    json.dumps(begin.tolist()),
                                    json.dumps(end.tolist()),
                                )
                            )
    return rows, witness, details


def lock(path, out):
    with archive(path) as z:
        nominal = read_member(z, CLEAN)
    assert len(nominal) == 9743 and not nominal[:, -1].any()
    win = windows(nominal)
    mid = len(win.start) // 2
    cuts, layouts, costs = selected(
        Windows(win.start[:mid], win.values[:mid]), Windows(win.start[mid:], win.values[mid:])
    )
    (out / "wds-pressure-lock.json").write_text(
        json.dumps(
            dict(caps=cuts.tolist(), layouts=layouts, dev=mid, cal=len(win.start) - mid), indent=1
        )
        + "\n"
    )
    write_rows(out / "wds-pressure-selection.csv", "method layout ambiguous_calibration", costs)


def grade(path, out, plan):
    record = json.loads(plan.read_text())
    cuts = record["caps"]
    layouts = {k: tuple(map(tuple, g)) for k, g in record["layouts"].items()}
    rows, witnesses, details = [], [], []
    with archive(path) as z:
        for j, member in enumerate(LEAKS, 1):
            vals = read_member(z, member)
            assert len(vals) == (1368, 1385, 1355)[j - 1]
            result = evaluate(f"leak{j}", windows(vals), cuts, layouts)
            for collection, part in zip((rows, witnesses, details), result, strict=True):
                collection.extend(part)
    write_rows(
        out / "wds-pressure-results.csv",
        "run method layout controls flow_rel_error cap_index cap_psi pressure_padding_psi windows eligible ambiguous ambiguous_cross_mode",
        rows,
    )
    write_rows(
        out / "wds-pressure-witnesses.csv",
        "run method controls kind start_a start_b mode_a mode_b pressure_a_low pressure_a_high pressure_b_low pressure_b_high gap_psi common_low common_high",
        witnesses,
    )
    write_rows(
        out / "wds-pressure-windows.csv",
        "run method controls start_row mode pressure_low pressure_high ambiguous",
        details,
    )


def timescale(path, out, plan):
    record = json.loads(plan.read_text())
    cuts = record["caps"]
    layouts = {k: tuple(map(tuple, g)) for k, g in record["layouts"].items()}
    rows = []
    with archive(path) as z:
        for run, member in enumerate(LEAKS, 1):
            data = read_member(z, member)
            for length in (1, 5, 10, 40):
                win = windows(data, length)
                press, mode = win.pressure(), win.labels()
                for method, layout in layouts.items():
                    features = win.features(layout)
                    for controls in (False, True):
                        same = matching(*boxes(win, features, 0.01, controls))
                        for ci, cap in enumerate(cuts):
                            for pad in (0, 0.05, 0.10):
                                diff, eligible = opposite(press, cap, pad)
                                joint = same & diff
                                a, b = np.where(np.triu(joint, k=1))
                                gaps = (
                                    np.maximum(press[a, 0] - press[b, 1], press[b, 0] - press[a, 1])
                                    - 2 * pad
                                )
                                cross = joint & (mode[:, None] != mode)
                                rows.append(
                                    (
                                        f"leak{run}",
                                        length,
                                        method,
                                        int(controls),
                                        ci,
                                        pad,
                                        len(press),
                                        eligible,
                                        int(joint.any(axis=1).sum()),
                                        len(a),
                                        float(gaps.max(initial=0)),
                                        int(cross.any(axis=1).sum()),
                                    )
                                )
    write_rows(
        out / "wds-pressure-timescale.csv",
        "run length method controls cap_index padding windows eligible ambiguous pairs maximum_gap_psi ambiguous_cross_mode",
        rows,
    )


def matched_density(path, out, plan):
    record = json.loads(plan.read_text())
    cap = record["caps"][1]
    layouts = {k: tuple(map(tuple, g)) for k, g in record["layouts"].items()}
    rng = np.random.default_rng(20261202)
    rows = []
    with archive(path) as z:
        for run, member in enumerate(LEAKS, 1):
            data = read_member(z, member)
            long = windows(data)
            p = long.pressure()
            reference = [
                (long.labels() == mode) & valid
                for mode in (0, 1)
                for valid in (p[:, 1] < cap, p[:, 0] > cap)
            ]
            for length in (1, 5, 10):
                short = windows(data, length)
                p = short.pressure()
                indicators = [
                    (short.labels() == mode) & valid
                    for mode in (0, 1)
                    for valid in (p[:, 1] < cap, p[:, 0] > cap)
                ]
                draws = [
                    np.sort(
                        np.concatenate(
                            [
                                rng.choice(np.flatnonzero(available), int(needed.sum()), replace=False)
                                for needed, available in zip(reference, indicators, strict=True)
                            ]
                        )
                    )
                    for _ in range(128)
                ]
                short_features = {method: short.features(layout) for method, layout in layouts.items()}
                for sample, ids in enumerate(draws):
                    sampled = Windows(short.start[ids], short.values[ids])
                    differing, num = opposite(p[ids], cap, 0)
                    assert num == len(ids)
                    for method, values in short_features.items():
                        for controls in (False, True):
                            common = matching(*boxes(sampled, values[ids], 0.01, controls)) & differing
                            rows.append(
                                (
                                    f"leak{run}",
                                    length,
                                    sample,
                                    method,
                                    int(controls),
                                    num,
                                    int(common.any(axis=1).sum()),
                                )
                            )
    write_rows(
        out / "wds-pressure-density.csv", "run length draw method controls eligible ambiguous", rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["lock", "grade", "timescale", "density"])
    parser.add_argument("--archive", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--lock-file", type=Path, default=ROOT / "wds-pressure-lock.json")
    args = parser.parse_args()
    if args.mode == "lock":
        lock(args.archive, args.output)
    elif args.mode == "grade":
        grade(args.archive, args.output, args.lock_file)
    elif args.mode == "timescale":
        timescale(args.archive, args.output, args.lock_file)
    else:
        matched_density(args.archive, args.output, args.lock_file)
