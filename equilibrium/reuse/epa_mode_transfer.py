"""Retrospective head-limit checks on six EPA plumbing bench configurations."""

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog


HERE = Path(__file__).resolve().parent
SOURCE = "https://pasteur.epa.gov/uploads/10.23719/1526414/figure_data.xlsx"
DIGEST = "9c7e1e986d9beb9325e693bf5e064d747502334e52a30e1fc68a521e4b54bd5e"
PATH = HERE.parents[1] / ".cache" / "pressure-data" / "epa-1526414-figure-data.xlsx"
CAPS = (20, 30, 40)
MODES = {mode: i for i, mode in enumerate("CHM")}
FIXTURES = ("F1", "F2", "F3", "F4", "SH1", "SH2")
XLS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


@dataclass(frozen=True)
class Record:
    label: int
    mode: str
    pressure: tuple[F, F]
    flow: tuple[F, F]


def source_rows():
    if not PATH.exists():
        with urlopen(SOURCE, timeout=30) as response:
            content = response.read(2_000_001)
        assert sha256(content).hexdigest() == DIGEST
        PATH.parent.mkdir(parents=True, exist_ok=True)
        PATH.write_bytes(content)
    assert sha256(PATH.read_bytes()).hexdigest() == DIGEST
    with ZipFile(PATH) as workbook:
        root = ET.fromstring(workbook.read("xl/workbook.xml"))
        names = [n.attrib["name"] for n in root.findall("s:sheets/s:sheet", XLS)]
        assert tuple(names) == (*FIXTURES, "TOL")
        strings = ["".join(x.itertext()) for x in ET.fromstring(
            workbook.read("xl/sharedStrings.xml"))]
        groups = {}
        for fixture in FIXTURES:
            page = names.index(fixture) + 1
            root = ET.fromstring(workbook.read(f"xl/worksheets/sheet{page}.xml"))
            rows = []
            for item in root.findall("s:sheetData/s:row", XLS):
                row = {}
                for cell in item:
                    value = cell.find("s:v", XLS)
                    if value is not None and value.text is not None:
                        name = cell.attrib["r"].rstrip("0123456789")
                        row[name] = (strings[int(value.text)] if cell.get("t") == "s"
                                     else value.text)
                rows.append(row)
            headers, *rows = rows
            groups[fixture] = [{headers[key]: val for key, val in row.items()} for row in rows]
    return groups


def interval(center, sd, width):
    value, pad = F(center), F(sd) * width
    assert value > pad >= 0
    return value - pad, value + pad


def records(fixture, rows, width):
    output = []
    for row in rows:
        mode = row[fixture]
        assert mode in MODES
        assert all(name == fixture or name not in row for name in FIXTURES)
        output.append(Record(int(row["Combination"]), mode,
                             interval(row["entry pressure"], row["press std"], width),
                             interval(row["total flow"], row["flow std"], width)))
    return output


def multiply_edges(node, record):
    mode = MODES[record.mode]
    lo, hi = record.flow
    return [(mode, node, hi), (node, mode, 1 / lo)]


def graph(calibration):
    first = len(MODES)
    edges = []
    for i, target in enumerate(calibration, first):
        edges.extend(multiply_edges(i, target))
        for j, other in enumerate(calibration, first):
            if i != j and target.pressure[1] <= other.pressure[0]:
                edges.append((j, i, F(1)))
    return first + len(calibration), edges


def ratio_feasible(size, edges):
    """Give a positive witness or a cycle whose product is below one."""
    values, predecessor = [F(1)] * size, [None] * size
    for _ in range(size):
        changed = None
        for i, j, ratio in edges:
            bound = ratio * values[i]
            if bound < values[j]:
                predecessor[j] = (i, ratio)
                values[j] = bound
                changed = j
        if changed is None:
            assert all(0 < values[j] <= ratio * values[i] for i, j, ratio in edges)
            return True, None, ()
    for _ in range(size):
        changed, _ = predecessor[changed]
    node, product = changed, F(1)
    cycle = [node]
    while True:
        node, ratio = predecessor[node]
        product *= ratio
        cycle.append(node)
        if node == changed:
            break
    assert 0 < product < 1
    return False, product, tuple(reversed(cycle))


def feasible(size, edges):
    answer, product, cycle = ratio_feasible(size, edges)
    # An independent bounded-margin LP confirms existence of strictly positive
    # values. The mixed-mode scale fixes normalization.
    mat = np.zeros((len(edges) + size, size + 1))
    for k, (i, j, ratio) in enumerate(edges):
        mat[k, j] += 1
        mat[k, i] -= float(ratio)
    for j, row in enumerate(mat[len(edges):]):
        row[j], row[-1] = -1, 1
    obj = np.zeros(size + 1)
    obj[-1] = -1
    bounds = [(0, None)] * size + [(0, 1)]
    bounds[MODES["M"]] = (1, 1)
    independent = linprog(obj, A_ub=mat, b_ub=np.zeros(mat.shape[0]),
                          bounds=bounds, method="highs")
    assert independent.status in (0, 2)
    assert answer == (independent.success and independent.x[-1] > 1e-7)
    return answer, product, cycle


def extra_flow_factor(size, edges):
    def accepts(factor):
        expanded = [(i, j, ratio * factor if min(i, j) < len(MODES) else ratio)
                    for i, j, ratio in edges]
        return ratio_feasible(size, expanded)[0]

    lo, hi = F(1), F(2)
    assert not accepts(lo) and accepts(hi)
    for _ in range(24):
        mid = (lo + hi) / 2
        if accepts(mid):
            hi = mid
        else:
            lo = mid
    return lo, hi


def classify(size, edges, calibration, target, cap):
    target_edges = multiply_edges(size, target)
    passing = [(i, size, F(1)) for i, row in enumerate(calibration, len(MODES))
               if row.pressure[0] >= cap]
    failing = [(size, i, F(1)) for i, row in enumerate(calibration, len(MODES))
               if row.pressure[1] <= cap]
    yes, _, _ = feasible(size + 1, edges + target_edges + passing)
    no, _, _ = feasible(size + 1, edges + target_edges + failing)
    assert yes or no
    if not yes:
        return "reject"
    if not no:
        return "pass"
    return "unresolved"


def pressure_verdict(bounds, cap):
    lo, hi = bounds
    if hi <= cap:
        return "pass"
    if lo > cap:
        return "reject"
    return "unresolved"


def compute():
    source = source_rows()
    fits, predictions = [], []
    for width in (0, 1):
        for fixture, rows in source.items():
            observed = records(fixture, rows, width)
            size, edges = graph(observed)
            compatible, product, cycle = feasible(size, edges)
            mix = [row for row in observed if row.mode == "M"]
            anchor = mix[3]
            assert len(mix) == 7 and 25 < sum(anchor.pressure) / 2 < 35
            cold = [row for row in observed if row.mode == "C"]
            pure = [row for row in observed if row.mode != "M"]
            names = [*MODES, *(f"row{row.label}" for row in observed)]
            expansion = (F(1), F(1)) if compatible else extra_flow_factor(size, edges)
            fits.append(dict(
                fixture=fixture, width_sd=width, rows=len(observed), anchor=anchor.label,
                full_fit=int(compatible), cycle_product="" if product is None else f"{float(product):.9f}",
                cycle=" ".join(names[i] for i in cycle), expand_factor_lo=str(expansion[0]),
                expand_factor_hi=str(expansion[1])))
            for target in mix:
                if target == anchor:
                    continue
                designs = (
                    ("mixed_anchor", [anchor]),
                    ("cold_anchor", [*cold, anchor]),
                    ("both_anchor", [*pure, anchor]),
                    ("other_mixed", [r for r in mix if r != target]),
                )
                for method, calibration in designs:
                    size, edges = graph(calibration)
                    valid, _, _ = feasible(size, edges)
                    for cap in CAPS:
                        outcome = ("incompatible" if not valid else
                                   classify(size, edges, calibration, target, cap))
                        predictions.append(make_row(fixture, width, target, cap, method, outcome))
                for exponent in (1, 2):
                    lo = anchor.pressure[0] * (target.flow[0] / anchor.flow[1])**exponent
                    hi = anchor.pressure[1] * (target.flow[1] / anchor.flow[0])**exponent
                    for cap in CAPS:
                        outcome = pressure_verdict((lo, hi), cap)
                        predictions.append(make_row(fixture, width, target, cap,
                                                    f"power_{exponent}", outcome))
    assert sum(r["rows"] for r in fits if r["width_sd"] == 1) == 127
    assert len(predictions) == 2 * 6 * 6 * len(CAPS) * 6
    return fits, predictions


def make_row(fixture, width, target, cap, method, outcome):
    return dict(fixture=fixture, width_sd=width, blind_combination=target.label, cap_psi=cap,
                method=method, observed=pressure_verdict(target.pressure, cap), predicted=outcome)


def archive(name, rows, verify):
    file = HERE / f"epa-mode-transfer-{name}.csv"
    if verify:
        with file.open(newline="") as stream:
            assert [{k: str(v) for k, v in row.items()} for row in rows] == list(csv.DictReader(stream))
    else:
        with file.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    fits, predictions = compute()
    archive("fit", fits, args.verify)
    archive("holdout", predictions, args.verify)
    print(f"Checked {len(fits)} fixture/width fit cases and {len(predictions)} physical pressure-cap predictions.")
