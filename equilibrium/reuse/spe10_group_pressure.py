"""Compare grouped and single-footprint reads on a sealed SPE10 spatial holdout."""

import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns, process_time
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog

from fixed_geometry import MASK, nominal_field
from heldout_pressure_moments import Catalogue
from spe10 import pressure, reservoir
from taper import GROUP, Independent, N, Plenum, TOP


ROOT = Path(__file__).parent
STRIPS = {"first": (158, 22, (1.025, 1.035, 1.045, 1.05370)),
          "second": (188, 40, (1.08245, 1.09969, 1.12485))}
AUDIT_LAYERS = (1, 18, 35, 36, 60, 85)
READ_BUDGETS = {"single4": 4, "group4": 4, "single6": 6}
METHODS = ("coarse", *READ_BUDGETS, "field", "material", "cg")
GUARD = 1e-7
VALID = MASK < 1
ROW = ("formation", "layer", "sha256", "cap", "method", "initial", "final", "reads",
       "cells_accessed", "distinct_cells", "exact_checks", "nominal_rhs")


def windows(raw, strip):
    y, x, _ = STRIPS[strip]
    for i, tile in enumerate(raw[0, :, y:y+32, x:x+16]):
        assert np.all(np.isfinite(tile) & (tile > 0))
        assert np.array_equal(tile, raw[1, i, y:y+32, x:x+16])
        material = np.repeat(tile, 2, axis=1) / np.sqrt(tile.min() * tile.max())
        formation = "Tarbert" if i < 35 else "Upper Ness"
        yield formation, i + 1, sha256(tile.astype("<f8").tobytes()).hexdigest(), material


def source(path):
    raw = reservoir()
    if path is not None:
        with path.open("rb") as stream:
            assert sha256(stream.read()).hexdigest() == "12293c23688069c9600d3498c2ca62c59437daf8dbf4c61efec4a0538cb772e0"
        with ZipFile(path) as archive:
            official = np.fromstring(archive.read("spe_perm.dat"), sep=" ").reshape(raw.shape)
        np.testing.assert_array_equal(raw, official)
        print("Both source archives contain the same 3,366,000 permeability values.", flush=True)
    return raw


def intervals(hit_low, hit_high):
    return 1 / (1 - np.clip(hit_low, 0, 1) / 2) - GUARD, 1 + np.clip(hit_high, 0, 1) + GUARD


def verdict(low, high, cap):
    if np.max(low) > cap:
        return "reject"
    return "accept" if np.max(high) <= cap else "unresolved"


def finish(initial, high, cap, exact):
    if initial != "unresolved":
        return initial, 0
    members = np.flatnonzero(high > cap)
    order = members[np.argsort(-high[members], kind="stable")]
    for count, member in enumerate(order, 1):
        if exact(member) > cap:
            return "reject", count
    return "accept", len(order)


class Decode:
    def __init__(self):
        cells = np.flatnonzero(TOP.ravel())
        region, column = GROUP[cells], cells % N
        pairs, self.cell_variables = np.unique(np.stack((region, column), axis=1),
                                                axis=0, return_inverse=True)
        self.cell_variables = self.cell_variables.ravel()
        self.starts = np.flatnonzero(np.r_[True, np.diff(pairs[:, 0]) != 0])
        self.regions = np.equal.outer(pairs[self.starts, 0], pairs[:, 0]).astype(float)
        self.hit = np.equal.outer(np.arange(len(MASK)), pairs[:, 1]) | np.equal.outer(
            np.arange(len(MASK)), pairs[:, 1] + 1)
        self.basic_low = np.minimum.reduceat(self.hit, self.starts, axis=-1)
        self.basic_high = np.maximum.reduceat(self.hit, self.starts, axis=-1)
        self.slopes = np.array([-1, 0, 1])
        self.raw_masks = VALID & TOP
        self.single_endpoints = tuple((i,) for i in range(len(MASK)))
        self.group_endpoints = tuple((i, i + 1) for i in range(len(MASK) - 1))
        self.tables = {}
        for covered in (*self.single_endpoints, *self.group_endpoints):
            member = np.any(self.hit[list(covered)], axis=0)
            coefficients = self.hit[None, :, :] - self.slopes[:, None, None] * member
            low = np.minimum.reduceat(coefficients, self.starts, axis=-1)
            high = np.maximum.reduceat(coefficients, self.starts, axis=-1)
            self.tables[covered] = (member, low, high)

    def record(self, field):
        variables = np.bincount(self.cell_variables, weights=field[TOP], minlength=self.hit.shape[1])
        mass = self.regions @ variables
        background = np.sum(VALID * (field * ~TOP), axis=(1, 2))
        return variables, mass, background

    def read(self, covered, variables, mass, background, audit):
        member, low, high = self.tables[covered]
        value = variables[member].sum()
        intercept = self.slopes[:, None] * value
        lower = np.max(intercept + low @ mass, axis=0)
        upper = np.min(intercept + high @ mass, axis=0)
        if audit:
            rows, replies = np.vstack((self.regions, member)), np.r_[mass, value]
            for j, target in enumerate(self.hit):
                lo = linprog(target.astype(float), A_eq=rows, b_eq=replies, method="highs")
                hi = linprog(-target.astype(float), A_eq=rows, b_eq=replies, method="highs")
                assert lo.success and hi.success
                np.testing.assert_allclose([lower[j], upper[j]], [lo.fun, -hi.fun], atol=1e-8, rtol=0)
        return lower + background, upper + background

    def run(self, record, method, cap, audit=False):
        variables, mass, background = record
        low, high = self.basic_low @ mass + background, self.basic_high @ mass + background
        raw = np.zeros((N, N), dtype=bool)
        choices = self.group_endpoints if method == "group4" else self.single_endpoints
        visited = set()
        accesses = 0
        for _ in range(READ_BUDGETS.get(method, 0)):
            pressure_low, pressure_high = intervals(low, high)
            if verdict(pressure_low, pressure_high, cap) != "unresolved":
                break
            pending = pressure_high > cap
            eligible = [c for c in choices if c not in visited and any(pending[j] for j in c)]
            if not eligible:
                break
            covered = max(eligible, key=lambda c: (max(pressure_high[j] for j in c if pending[j]),
                                                    sum(pending[j] for j in c), -c[0]))
            lower, upper = self.read(covered, variables, mass, background, audit)
            low, high = np.maximum(low, lower), np.minimum(high, upper)
            visited.add(covered)
            pixels = np.any(self.raw_masks[list(covered)], axis=0)
            accesses += int(pixels.sum())
            raw |= pixels
        return (*intervals(low, high), len(visited), accesses, int(raw.sum()))


def screen(decoder, material, field, nominal, method, cap, audit=False):
    if method == "field":
        hit = np.sum(VALID * field, axis=(1, 2))
        return *intervals(hit, hit), 0, 0, 0
    if method == "material":
        changed = material * MASK
        lower = (1 / changed.mean(axis=1)).mean(axis=1) / nominal
        upper = 1 / (1 / (1 / changed).mean(axis=2)).mean(axis=1) / nominal
        return lower - GUARD, upper + GUARD, 0, 0, 0
    return decoder.run(decoder.record(field), method, cap, audit)


def results(raw, strip):
    decoder, flow, head, catalogue = Decode(), Plenum(), Independent(N), Catalogue(N)
    _, _, caps = STRIPS[strip]
    rows, traces = [ROW], []
    start = process_time()
    for formation, layer, digest, material in windows(raw, strip):
        nominal, field = nominal_field(flow, material)
        independent, reference_field = nominal_field(head, material)
        np.testing.assert_allclose(nominal, independent, rtol=GUARD, atol=0)
        np.testing.assert_allclose(field, reference_field, rtol=1e-6, atol=1e-9)
        candidates = material * MASK
        actual = np.array([flow.pressure(a) / nominal for a in candidates])
        reference = np.array([pressure(head, a) / independent for a in candidates])
        np.testing.assert_allclose(actual, reference, rtol=0, atol=GUARD)
        traces.append((layer, digest, [round(float(v), 10) for v in actual],
                       [round(float(v), 10) for v in reference]))
        for cap in caps:
            expected = "accept" if max(reference) <= cap else "reject"
            for method in METHODS:
                if method == "cg":
                    final, count, rhs, _, trial, checked, _ = catalogue.method(material, cap, "cg")
                    initial = verdict(*trial, cap)
                    assert all(lo - GUARD <= reference[j] <= hi + GUARD for j, lo, hi in checked)
                    reads = accesses = distinct = 0
                else:
                    audit = layer in AUDIT_LAYERS and cap == caps[0] and method in READ_BUDGETS
                    low, high, reads, accesses, distinct = screen(decoder, material, field, nominal,
                                                                 method, cap, audit)
                    assert np.all(low <= reference + GUARD) and np.all(reference <= high + GUARD)
                    initial = verdict(low, high, cap)
                    final, count = finish(initial, high, cap, reference.__getitem__)
                    rhs = 0
                assert initial in (expected, "unresolved") and final == expected
                rows.append((formation, layer, digest, f"{cap:.5f}", method, initial, final, reads,
                             accesses, distinct, count, rhs))
        if process_time() - start > 180:
            raise RuntimeError(f"CPU budget exceeded after layer {layer}")
    return rows, traces


def timings(raw, strip, result):
    decoder, flow, catalogue = Decode(), Plenum(), Catalogue(N)
    cap = STRIPS[strip][2][1]
    with result.open(newline="") as stream:
        expected = {(int(row["layer"]), row["method"]): (row["final"], int(row["reads"]),
                                                         int(row["exact_checks"]))
                    for row in csv.DictReader(stream) if float(row["cap"]) == cap}
    rows = [("formation", "layer", "repeat", "method", "verdict", "reads", "exact_checks", "wall_ns")]
    for formation, layer, _, material in windows(raw, strip):
        if layer not in AUDIT_LAYERS:
            continue
        for repeat in range(3):
            shift = layer + repeat
            for offset in range(len(METHODS)):
                method = METHODS[(shift + offset) % len(METHODS)]
                if method == "cg":
                    final, count, _, duration, _, _, _ = catalogue.method(material, cap, "cg")
                    reads = 0
                else:
                    start = perf_counter_ns()
                    nominal, field = nominal_field(flow, material)
                    low, high, reads, _, _ = screen(decoder, material, field, nominal, method, cap)
                    def exact(j):
                        return flow.pressure(material * MASK[j]) / nominal

                    final, count = finish(verdict(low, high, cap), high, cap, exact)
                    duration = perf_counter_ns() - start
                assert (final, reads, count) == expected[layer, method]
                rows.append((formation, layer, repeat, method, final, reads, count, duration))
    return rows


def save(path, rows):
    temp = path.with_suffix(".pending")
    with temp.open("w", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--timing", action="store_true")
    parser.add_argument("--strip", choices=STRIPS, default="first")
    parser.add_argument("--paired-archive", type=Path, help="Optional official Model 2 zip to cross-check")
    args = parser.parse_args()
    name = "spe10-group-pressure" if args.strip == "first" else "spe10-group-pressure-second"
    result, truth = ROOT / f"{name}.csv", ROOT / f"{name}-truth.json.gz"
    if args.strip == "second":
        with gzip.open(ROOT / "spe10-group-pressure-truth.json.gz", "rt") as stream:
            maxima = [max(row[3]) for row in json.load(stream)]
        caps = tuple(round(float(v), 5) for v in np.quantile(maxima, [0.25, 0.50, 0.75]))
        assert STRIPS["second"][2] == caps
    raw = source(args.paired_archive)
    if args.timing:
        rows = timings(raw, args.strip, result)
        save(ROOT / f"{name}-timing.csv", rows)
        print(f"Timed {len(rows) - 1} replays.")
        return
    rows, traces = results(raw, args.strip)
    payload = gzip.compress(json.dumps(traces, separators=(",", ":")).encode(), mtime=0)
    if args.verify:
        with result.open(newline="") as stream:
            assert list(csv.reader(stream)) == [list(map(str, row)) for row in rows]
        assert gzip.decompress(truth.read_bytes()) == gzip.decompress(payload)
    else:
        save(result, rows)
        truth.write_bytes(payload)
    print(f"Checked {len(rows) - 1} verdicts on {len(traces)} SPE10 layers.")


if __name__ == "__main__":
    main()
