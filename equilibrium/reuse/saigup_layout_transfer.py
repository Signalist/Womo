"""Install meters using a donor layer, then grade their pressure certificates."""

import argparse
import csv
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from saigup_inlet import ROOT, fixed_flux, fixed_head, layouts, read_source, service, strip
from saigup_meter_error import PairEnvelope, worst_report

STARTS = (0, 30, 60, 90)
LAYERS = (5, 15)
PRIMARY = 0.0025
FREE, SINGLE, DOUBLE = 0, 1, 2


def write_rows(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields.split())
        writer.writerows(rows)


def flow(network):
    a, b, g, src, m, r = network
    head, _ = fixed_flux(a, b, g, src)
    q = (head[src] - head[b[:m]]) / r
    assert min(q) > -1e-10 and abs(q.sum() - 1) < 1e-7
    return head[src], q


class LocalScore:
    """Count two-port decisions using only reports that touch the two ports."""

    def __init__(self, shares, pressure_ratio, tolerance):
        m = len(shares)
        self.m = m
        self.shares = shares
        self.factor = (1 + tolerance) / (1 - tolerance)
        guard = 2e-9 * pressure_ratio
        excess = 2 / m**2
        self.pass_energy = excess - guard
        self.reject_energy = 2 * pressure_ratio * (excess + guard) / (pressure_ratio + excess + guard)

    def decided(self, low, high):
        return int(low > self.reject_energy or high < self.pass_energy)

    def block(self, i, kind):
        if kind == FREE:
            return (0.0, 1.0), 0
        width = 1 if kind == SINGLE else 2
        v = self.shares[i : i + width].sum()
        lo, hi = v / self.factor, min(1.0, v * self.factor)
        if kind == SINGLE:
            return (lo**2, hi**2), 0
        return (0.0, hi**2), self.decided(lo**2 / 2, hi**2)

    def count(self, groups):
        mapping = {g[0]: len(g) for g in groups}
        i, total, previous = 0, 0, None
        while i < self.m:
            kind = mapping.get(i, FREE)
            endpoints, internal = self.block(i, kind)
            total += internal
            if previous is not None:
                total += self.decided(previous[0] + endpoints[0], previous[1] + endpoints[1])
            previous = endpoints
            i += max(1, kind)
        return total

    def optimize(self, budget, kinds):
        @lru_cache(None)
        def block(i, kind):
            return self.block(i, kind)

        @lru_cache(None)
        def best(i, remaining, previous):
            if i == self.m:
                return (0, 0, ()) if remaining == 0 else None
            if remaining > self.m - i:
                return None
            options = []
            for kind in (FREE, *kinds):
                width = max(1, kind)
                if i + width > self.m or (kind and remaining == 0):
                    continue
                continuation = best(i + width, remaining - int(kind != FREE), kind)
                if continuation is None:
                    continue
                score, direct, groups = continuation
                endpoint, internal = block(i, kind)
                score += internal
                if i:
                    prev, _ = block(i - max(1, previous), previous)
                    score += self.decided(prev[0] + endpoint[0], prev[1] + endpoint[1])
                if kind:
                    groups = (tuple(range(i, i + width)),) + groups
                options.append((score, direct + int(kind == SINGLE), groups))
            return min(options, key=lambda v: (-v[0], -v[1], v[2])) if options else None

        score, _, groups = best(0, budget, FREE)
        assert len(groups) == budget and self.count(groups) == score
        return groups


def test_placement():
    for q in (np.array([1, 2, 6, 4, 1, 2, 5, 4, 3.0]), np.ones(9)):
        score = LocalScore(q / q.sum(), 3.0, PRIMARY)
        for kinds in ((SINGLE,), (DOUBLE,), (SINGLE, DOUBLE)):
            candidates = [tuple(range(i, i + k)) for i in range(len(q)) for k in kinds if i + k <= len(q)]
            for budget in (1, 2, 3):
                options = [
                    groups
                    for groups in combinations(candidates, budget)
                    if len(set(i for g in groups for i in g)) == sum(map(len, groups))
                ]
                brute = min(
                    options,
                    key=lambda groups: (-score.count(groups), -sum(len(g) == 1 for g in groups), groups),
                )
                assert score.optimize(budget, kinds) == brute


def donor_layouts(shares, ratio, m):
    # Integrate the same donor mass over the new rank-bin boundaries.
    cumulative = np.r_[0.0, np.cumsum(shares)] / sum(shares)
    estimate = np.diff(np.interp(np.linspace(0, 1, m + 1), np.linspace(0, 1, len(cumulative)), cumulative))
    score = LocalScore(estimate, ratio, PRIMARY)
    prior = layouts(m)
    groups = score.optimize(4, (DOUBLE,))
    result = {
        "zero": (),
        "spaced-direct": prior["direct4"],
        "spaced-pairs": prior["dispersed"],
        "central-direct": [(i,) for i in range((m - 4) // 2, (m - 4) // 2 + 4)],
        "largest-direct": [(i,) for i in sorted(sorted(range(m), key=lambda j: -estimate[j])[:4])],
        "chosen-direct": score.optimize(4, (SINGLE,)),
        "chosen-pairs": groups,
        "chosen-mixed": score.optimize(4, (SINGLE, DOUBLE)),
        "pair-constituents": [(i,) for g in groups for i in g],
        "eight-direct": score.optimize(8, (SINGLE,)),
    }
    return {
        name: {"groups": [list(map(int, g)) for g in placement], "proxy_score": score.count(placement)}
        for name, placement in result.items()
    }


def lock(archive, out):
    test_placement()
    donor = read_source(archive, 10)
    targets = {layer: read_source(archive, layer) for layer in LAYERS}
    specs, times = [], []
    for start in STARTS:
        begin = perf_counter()
        reference = strip(*donor, start)
        p, q = flow(reference)
        donor_seconds = perf_counter() - begin
        for layer, data in targets.items():
            try:
                m = strip(*data, start)[4]
            except ValueError as exc:
                specs.append({"start": start, "layer": layer, "failed": str(exc)})
                continue
            begin = perf_counter()
            rules = donor_layouts(q, p / reference[-1], m)
            times.append((layer, start, donor_seconds, perf_counter() - begin))
            specs.append({"start": start, "layer": layer, "ports": m, "rules": rules})
    (out / "saigup-layout-lock.json").write_text(json.dumps(specs, indent=2, sort_keys=True) + "\n")
    write_rows(
        out / "saigup-layout-setup.csv", "layer strip donor_geometry_and_solve_s placement_suite_s", times
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["lock"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    lock(args.archive, args.output)
