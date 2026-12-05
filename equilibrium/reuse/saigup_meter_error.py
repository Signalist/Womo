"""Certify pressure decisions for every admissible flow-meter report."""

import argparse
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from xml.etree import ElementTree

import numpy as np

from saigup_inlet import ROOT, fixed_flux, layouts, read_source, strip
from saigup_pair_bounds import pair_projection, squared_range


def save(path, fields, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)


def prover(path, output, switch):
    xml = ElementTree.parse(path)
    assert "10.3390/s26092649" in [x.text for x in xml.iter("article-id")]

    def table(identifier):
        table_node = xml.find(f".//table-wrap[@id='sensors-26-02649-t00{identifier}']")
        return [
            ["".join(e.itertext()).strip().replace("−", "-") for e in row]
            for row in table_node.findall(".//tbody/tr")
        ]

    errors, uncertainties = table(3), table(4)
    source_rows = "\n".join("|".join(row) for row in errors + uncertainties)
    assert (
        sha256(source_rows.encode()).hexdigest()
        == "8b3c8edd0a770d62cf8c165326956750f809bf5807f4de8660db54c52b5a04b9"
    )
    uncertainty = {(r[1], r[2].replace(" ", "")): float(r[-1]) for r in uncertainties if len(r) == 5}
    records = []
    for flow, instruments, *columns in errors:
        if "+" not in instruments:
            continue
        values = list(map(float, columns[:-1]))
        repeated = float(columns[-1])
        assert len(values) == 6 and abs(stdev(values) - repeated) < 0.006
        # For measured ratio B/A=1+e and per-reading relative tolerance t,
        # a common true flow requires t >= |e|/(2+e).
        floor = max(abs(v) / (2 + v / 100) for v in values)
        # Rounding towards zero by half a last place gives the least possible
        # discrepancy at the stated hundredth-of-a-percentage-point resolution.
        nearest = [np.sign(v) * max(0.0, abs(v) - 0.005) / 100 for v in values]
        incompatible = sum(abs(e) / (2 + e) > switch for e in nearest)
        # Post-hoc within-setting check: calibrate the group-to-sum ratio on
        # the first printed repeat only. Allow independent rounding on both.
        base_lo, base_hi = 1 + (values[0] - 0.005) / 100, 1 + (values[0] + 0.005) / 100
        corrected = [(1 + e / 100) / (1 + values[0] / 100) - 1 for e in values[1:]]
        after_rounding = [
            end / base - 1
            for e in values[1:]
            for end, base in ((1 + (e - 0.005) / 100, base_hi), (1 + (e + 0.005) / 100, base_lo))
        ]
        assert max(abs(e) / (2 + e) for e in after_rounding) < switch
        records.append(
            (
                flow,
                instruments,
                len(values),
                min(values),
                max(values),
                mean(values),
                stdev(values),
                max(map(abs, values)) + 0.005,
                floor,
                incompatible,
                100 * max(map(abs, corrected)),
                100 * max(map(abs, after_rounding)),
                uncertainty[(flow, instruments.replace(" ", ""))],
            )
        )
    assert [int(row[0]) for row in records] == [8, 12, 16, 20, 24, 46]
    save(
        output / "prover-parallel-calibration.csv",
        "flow_m3_h transfer repeats min_pct max_pct mean_pct sd_pct rounded_envelope_pct common_min_pct exclude_switch corrected_max_pct corrected_rounded_max_pct expanded_pct",
        records,
    )


class PairEnvelope:
    """Project disjoint interval reports onto pairs of consecutive flows in parallel."""

    def __init__(self, m, groups):
        blocks = list(map(set, groups))
        rest = set(range(m)).difference(*blocks)
        self.has_rest = bool(rest)
        if rest:
            blocks.append(rest)
        forced, touched = [], []
        for j in range(m - 1):
            for target in ({j}, {j + 1}, {j, j + 1}):
                forced.append([block <= target for block in blocks])
                touched.append([bool(block & target) for block in blocks])
        self.forced = np.asarray(forced, dtype=float).T
        self.touched = np.asarray(touched, dtype=float).T

    def projection(self, lower, upper):
        """Bounds on each target flow and their sum, after enforcing total flow."""
        lo = np.maximum(np.atleast_2d(lower), 0)
        hi = np.minimum(np.atleast_2d(upper), 1)
        if self.has_rest:
            lo = np.column_stack((lo, np.zeros(len(lo))))
            hi = np.column_stack((hi, np.ones(len(hi))))
        lower = np.maximum(lo @ self.forced, 1 - hi @ (1 - self.forced)).reshape(len(lo), -1, 3)
        upper = np.minimum(hi @ self.touched, 1 - lo @ (1 - self.touched)).reshape(len(lo), -1, 3)
        lx, ly, ls = lower.transpose(2, 0, 1)
        ux, uy, us = upper.transpose(2, 0, 1)
        small, large = np.maximum(ls, lx + ly), np.minimum(us, ux + uy)
        return lx, ly, ux, uy, small, large

    def energy(self, lower, upper):
        lx, ly, ux, uy, small, large = self.projection(lower, upper)
        x = np.clip(small / 2, np.maximum(lx, small - uy), np.minimum(ux, small - ly))
        left, right = np.maximum(lx, large - uy), np.minimum(ux, large - ly)
        assert (small <= large + 1e-10).all() and (left <= right + 1e-10).all()
        return x * x + (small - x) ** 2, np.maximum(
            left**2 + (large - left) ** 2, right**2 + (large - right) ** 2
        )


def decisions(envelope, low, high, pressure, resistance, cap):
    elo, ehi = envelope.energy(low, high)
    p_low = pressure / (1 - resistance * elo / (2 * pressure))
    p_high = pressure + resistance * ehi
    return np.where(p_high < cap - 2e-9 * pressure, 1, np.where(p_low > cap + 2e-9 * pressure, -1, 0))


def bounds(values, radius, model, union):
    if model == "absolute":
        width = (2 if union else 1) * radius
        return values - width, values + width
    if union:
        ratio = (1 + radius) / (1 - radius)
        return values / ratio, values * ratio
    return values / (1 + radius), values / (1 - radius)


def worst_report(values, envelope, params, model, radius):
    guaranteed = decisions(envelope, *bounds(values, radius, model, True), *params)[0]
    count = np.count_nonzero(guaranteed)
    seen = len(guaranteed) + 1
    best = None
    # A witness attaining the analytic lower bound proves the shared-batch minimum.
    # Exhausting this finite grid without matching only gives an upper bound.
    delta = radius if model == "absolute" else radius * values
    for choices in ((0,), (-1, 1), (-1, 0, 1)):
        offsets = np.array(list(product(choices, repeat=len(values))), dtype=float)
        for batch in np.array_split(offsets, max(1, (len(offsets) + 127) // 128)):
            reports = values + batch * delta
            actual = decisions(envelope, *bounds(reports, radius, model, False), *params)
            assert (actual[:, guaranteed != 0] == guaranteed[guaranteed != 0]).all()
            counts = np.count_nonzero(actual, axis=1)
            i = np.argmin(counts)
            if counts[i] < seen:
                seen, best = counts[i], batch[i].astype(int)
            if seen == count:
                return guaranteed, seen, best
    return guaranteed, seen, best


def audit(archive, out):
    data = read_source(archive)
    with (ROOT / "saigup-pair-decisions.csv").open() as f:
        truth = {
            (int(row["strip"]), int(row["port"])): row
            for row in csv.DictReader(f)
            if row["scale"] == "1" and row["method"] == "full"
        }
    summaries, critical = [], []
    settings = [("absolute", 1 / 6400)] + [("relative", d) for d in (0.0, 0.001, 0.0025, 0.01, 0.02, 0.05)]
    # Extra checkpoints prove upper/lower cost dominance between sensitivity levels.
    settings.extend(("relative", d) for d in (0.00779, 0.023, 0.09))
    switch = None
    for start in (0, 30, 60, 90):
        a, b, g, source, m, r = strip(*data, start)
        head, _ = fixed_flux(a, b, g, source)
        p0 = head[source]
        q = (p0 - head[b[:m]]) / r
        cap = p0 + 2 * r / m**2
        params = (p0, r, cap)
        labels = np.array([int(truth[start, j]["final"]) for j in range(m - 1)])
        for method, groups in layouts(m).items():
            values = np.array([sum(q[list(group)]) for group in groups])
            envelope = PairEnvelope(m, groups)
            elo, ehi = envelope.energy(*bounds(values, 1 / 6400, "absolute", False))
            check = [squared_range(pair_projection(m, groups, values, 1 / 6400, j)) for j in range(m - 1)]
            np.testing.assert_allclose(np.c_[elo[0], ehi[0]], check, atol=1e-12)
            for model, radius in settings:
                guaranteed, witnessed, worst = worst_report(values, envelope, params, model, radius)
                assert (guaranteed[guaranteed != 0] == labels[guaranteed != 0]).all()
                summaries.append(
                    (
                        start,
                        m - 1,
                        method,
                        model,
                        radius,
                        int((guaranteed == 1).sum()),
                        int((guaranteed == -1).sum()),
                        int(witnessed),
                        ",".join(map(str, worst)),
                    )
                )
            if start == 30 and method == "dispersed":
                limit = np.sqrt((cap - 2e-9 * p0 - p0) / r)
                switch = (limit - values[0]) / (limit + values[0])
                # Shift all flow in the measured pair to the first port. Fund
                # the increment from unmeasured ports, keeping every other read.
                unmetered = sorted(set(range(m)).difference(*groups))
                witness = q.copy()
                witness[:2] = [limit, 0.0]
                witness[unmetered] *= 1 - (limit - values[0]) / sum(q[unmetered])
                alternative = np.array([sum(witness[list(group)]) for group in groups])
                common = np.maximum(values, alternative) * (1 - switch)
                assert min(witness) >= 0 and abs(sum(witness) - 1) < 1e-8
                assert (common <= np.minimum(values, alternative) * (1 + switch) + 1e-12).all()
                np.testing.assert_allclose(p0 + r * witness[0] ** 2, cap - 2e-9 * p0, atol=0)
            exact = decisions(envelope, values, values, *params)[0]
            for j in np.flatnonzero(exact):
                lo, hi = 0.0, 1.0 - 1e-8
                assert decisions(envelope, *bounds(values, hi, "relative", True), *params)[0, j] == 0
                for _ in range(36):
                    mid = (lo + hi) / 2
                    if decisions(envelope, *bounds(values, mid, "relative", True), *params)[0, j]:
                        lo = mid
                    else:
                        hi = mid
                critical.append((start, method, j, labels[j], lo, hi))
    save(
        out / "saigup-meter-robust.csv",
        "strip targets layout error_model half_width guaranteed_pass guaranteed_reject witness_count witness_signs",
        summaries,
    )
    save(
        out / "saigup-meter-critical.csv",
        "strip layout first_port verdict last_guaranteed first_unresolved",
        critical,
    )

    assert switch is not None
    first = min((row for row in critical if row[1] == "dispersed"), key=lambda row: row[-1])
    assert first[:3] == (30, "dispersed", 0) and first[-2] <= switch <= first[-1]

    def counts(radius, method):
        rows = [row for row in summaries if row[2:5] == (method, "relative", radius)]
        assert len(rows) == 4
        return sum(row[5] + row[6] for row in rows), sum(row[7] for row in rows)

    assert counts(0.0, "dispersed") == (6, 6) and counts(0.0, "direct8") == (10, 10)
    # Just above the first loss at most five of the six exact cases can certify.
    # Bigger tolerances can only remove robust decisions. Shared witnesses at
    # the left ends and pointwise guarantees at the right ends enclose each band.
    assert counts(0.00779, "direct8")[0] == 10
    for left, right in ((0.00779, 0.023), (0.023, 0.09)):
        assert 2 * counts(left, "dispersed")[1] <= counts(right, "direct8")[0]
    assert counts(0.09, "dispersed")[1] == 0
    return switch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("prover_xml", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    switch = audit(args.archive, args.output)
    prover(args.prover_xml, args.output, switch)
    print(f"Equal-price switch at relative tolerance {100*switch:.9f}%.")
