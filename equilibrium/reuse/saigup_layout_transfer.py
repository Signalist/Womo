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
from saigup_meter_error import PairEnvelope, bounds, decisions, worst_report

STARTS = (0, 30, 60, 90)
LAYERS = (5, 15)
PRICE_LAYERS = tuple(k for k in range(20) if k not in (5, 10, 15))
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

    def __init__(self, shares, pressure_ratio, tolerance, centered=False):
        m = len(shares)
        self.m = m
        self.shares = shares
        self.lower_divisor = (1 + tolerance) if centered else (1 + tolerance) / (1 - tolerance)
        self.upper_factor = 1 / (1 - tolerance) if centered else self.lower_divisor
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
        lo, hi = v / self.lower_divisor, min(1.0, v * self.upper_factor)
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

        def reward(i, previous, kind):
            endpoint, result = block(i, kind)
            if i:
                prev, _ = block(i - max(1, previous), previous)
                result += self.decided(prev[0] + endpoint[0], prev[1] + endpoint[1])
            return result

        score, _, groups = optimize_path(self.m, budget, kinds, reward)
        assert len(groups) == budget and self.count(groups) == score
        return groups


def optimize_path(m, budget, kinds, reward):
    """Best tiling for an additive score at successive block boundaries."""

    @lru_cache(None)
    def best(i, remaining, previous):
        if i == m:
            return (0, 0, ()) if remaining == 0 else None
        if remaining > m - i:
            return None
        options = []
        for kind in (FREE, *kinds):
            width = max(1, kind)
            if i + width > m or (kind and remaining == 0):
                continue
            continuation = best(i + width, remaining - int(kind != FREE), kind)
            if continuation is None:
                continue
            score, direct, groups = continuation
            score += reward(i, previous, kind)
            if kind:
                groups = (tuple(range(i, i + width)),) + groups
            options.append((score, direct + int(kind == SINGLE), groups))
        return min(options, key=lambda v: (-v[0], -v[1], v[2])) if options else None

    return best(0, budget, FREE)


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


def donor_score(shares, ratio, m):
    # Integrate the same donor mass over the new rank-bin boundaries.
    cumulative = np.r_[0.0, np.cumsum(shares)] / sum(shares)
    estimate = np.diff(np.interp(np.linspace(0, 1, m + 1), np.linspace(0, 1, len(cumulative)), cumulative))
    return LocalScore(estimate, ratio, PRIMARY)


def donor_layouts(shares, ratio, m):
    score = donor_score(shares, ratio, m)
    prior = layouts(m)
    groups = score.optimize(4, (DOUBLE,))
    result = {
        "zero": (),
        "spaced-direct": prior["direct4"],
        "spaced-pairs": prior["dispersed"],
        "central-direct": [(i,) for i in range((m - 4) // 2, (m - 4) // 2 + 4)],
        "largest-direct": [(i,) for i in sorted(sorted(range(m), key=lambda j: -score.shares[j])[:4])],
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


def priced_layouts(shares, ratio, m):
    score = donor_score(shares, ratio, m)

    def cost(groups):
        return (len(groups) + 1.5 * (m - 1 - score.count(groups)), len(groups))

    budgets = range(9)
    direct = [score.optimize(k, (SINGLE,)) for k in budgets]
    mixed = min((score.optimize(k, (SINGLE, DOUBLE)) for k in budgets), key=cost)
    centered = [tuple((j,) for j in range((m - k) // 2, (m - k) // 2 + k)) for k in budgets]
    result = {
        "zero": (),
        "priced-direct": min(direct, key=cost),
        "priced-mixed": mixed,
        "priced-center": min(centered, key=cost),
        "eight-direct": direct[-1],
        "mixed-constituents": tuple((i,) for group in mixed for i in group),
    }
    return {
        name: {"groups": [list(map(int, g)) for g in groups], "proxy_score": score.count(groups)}
        for name, groups in result.items()
    }


def price_lock(archive, out):
    test_placement()
    donor = read_source(archive, 10)
    reference = {}
    times, specs, cached = [], [], {}
    for start in STARTS:
        begin = perf_counter()
        network = strip(*donor, start)
        p, q = flow(network)
        reference[start] = (q, p / network[-1], perf_counter() - begin)
    for layer in PRICE_LAYERS:
        data = read_source(archive, layer)
        for start in STARTS:
            try:
                m = strip(*data, start)[4]
            except ValueError as exc:
                specs.append({"start": start, "layer": layer, "failed": str(exc)})
                continue
            q, ratio, seconds = reference[start]
            begin = perf_counter()
            reused = (start, m) in cached
            if not reused:
                cached[start, m] = priced_layouts(q, ratio, m)
            times.append((layer, start, m, seconds, int(reused), perf_counter() - begin))
            specs.append({"start": start, "layer": layer, "ports": m, "rules": cached[start, m]})
    records = [json.dumps(s, sort_keys=True, separators=(",", ":")) for s in specs]
    (out / "saigup-priced-lock.json").write_text("[\n" + ",\n".join(records) + "\n]\n")
    write_rows(
        out / "saigup-priced-setup.csv",
        "layer strip ports donor_geometry_and_solve_s reused selection_s",
        times,
    )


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


def timed_service(network, groups):
    """One digital deployment, including the nominal solve and actual fallbacks."""
    begin = perf_counter()
    pressure, q = flow(network)
    a, b, g, source, m, r = network
    cap = pressure + 2 * r / m**2
    values = np.array([sum(q[group]) for group in groups])
    envelope = PairEnvelope(m, groups)
    decision = decisions(envelope, *bounds(values, PRIMARY, "relative", False), pressure, r, cap)[0]
    final = decision.copy()
    for j in np.flatnonzero(decision == 0):
        changed = g.copy()
        changed[j : j + 2] *= 0.5
        head, _ = fixed_flux(a, b, changed, source)
        final[j] = 1 if head[source] <= cap else -1
    return final, int(np.count_nonzero(decision == 0)), perf_counter() - begin


def grade(archive, lock_path, out, priced=False):
    rows, results, timing = [], [], []
    specs = json.loads(lock_path.read_text())
    layers = PRICE_LAYERS if priced else LAYERS
    assert sorted((s["layer"], s["start"]) for s in specs) == sorted((k, a) for k in layers for a in STARTS)
    for layer in layers:
        begin = perf_counter()
        data = read_source(archive, layer)
        read_s = perf_counter() - begin
        for spec in (s for s in specs if s["layer"] == layer and "failed" not in s):
            start = spec["start"]
            begin = perf_counter()
            network = strip(*data, start)
            geometry_s = perf_counter() - begin
            a, b, g, source, m, r = network
            assert spec["ports"] == m
            nominal, q = flow(network)
            independent = fixed_head(a, b, g, source)
            np.testing.assert_allclose(nominal, independent, rtol=2e-8, atol=0)
            cap = nominal + 2 * r / m**2
            ref_cap = independent + 2 * r / m**2
            exact = []
            for j in range(m - 1):
                changed = g.copy()
                changed[j : j + 2] *= 0.5
                p = fixed_head(a, b, changed, source)
                head, _ = fixed_flux(a, b, changed, source)
                np.testing.assert_allclose(p, head[source], rtol=2e-8, atol=0)
                assert (p <= ref_cap) == (head[source] <= cap)
                exact.append(p)
            exact = np.asarray(exact)
            labels = np.where(exact <= ref_cap, 1, -1)
            _, approx, _, _, final, _, _, elapsed = service(network, "full", 0.0, False, 1.0, 2)
            np.testing.assert_allclose(approx, exact, rtol=2e-8, atol=0)
            assert np.array_equal(final, labels)
            timing.append((layer, start, "full", read_s, geometry_s, elapsed, 0))
            for name, rule in spec["rules"].items():
                groups = rule["groups"]
                values = np.array([sum(q[group]) for group in groups])
                envelope = PairEnvelope(m, groups)
                final, checked, elapsed = timed_service(network, groups)
                assert np.array_equal(final, labels)
                timing.append((layer, start, name, read_s, geometry_s, elapsed, checked))
                for t in (PRIMARY,) if priced else (0.0, PRIMARY, 0.01):
                    guaranteed, witnessed, signs = worst_report(
                        values, envelope, (nominal, r, cap), "relative", t
                    )
                    center = decisions(envelope, *bounds(values, t, "relative", False), nominal, r, cap)[0]
                    adverse = decisions(
                        envelope, *bounds(values * (1 + t * signs), t, "relative", False), nominal, r, cap
                    )[0]
                    for v in (guaranteed, center, adverse):
                        assert np.all((v == 0) | (v == labels))
                    local = LocalScore(q, nominal / r, t).count(groups)
                    count = np.count_nonzero(guaranteed)
                    assert local <= count <= witnessed == np.count_nonzero(adverse)
                    if t == PRIMARY:
                        assert checked == np.count_nonzero(center == 0)
                    rows.append(
                        (
                            layer,
                            start,
                            m - 1,
                            name,
                            t,
                            len(groups),
                            sum(map(len, groups)),
                            rule["proxy_score"],
                            local,
                            int((guaranteed == 1).sum()),
                            int((guaranteed == -1).sum()),
                            int(witnessed),
                            ",".join(map(str, signs)),
                        )
                    )
                    for j in range(m - 1):
                        results.append(
                            (
                                layer,
                                start,
                                j,
                                name,
                                t,
                                cap,
                                exact[j],
                                labels[j],
                                guaranteed[j],
                                adverse[j],
                                center[j],
                            )
                        )
    prefix = "saigup-priced" if priced else "saigup-layout"
    write_rows(
        out / f"{prefix}-comparison.csv",
        "layer strip targets method tolerance reports constituent_ports proxy_primary local pass reject witnessed signs",
        rows,
    )
    write_rows(
        out / f"{prefix}-decisions.csv",
        "layer strip first_port method tolerance cap fixed_head_pressure truth guaranteed adverse centered",
        results,
    )
    write_rows(
        out / f"{prefix}-service.csv",
        "layer strip method read_layer_s geometry_s nominal_screen_fallback_s fallbacks",
        timing,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["lock", "grade", "price-lock", "price-grade"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--lock-file", type=Path, default=None)
    args = parser.parse_args()
    if args.mode == "lock":
        lock(args.archive, args.output)
    elif args.mode == "price-lock":
        price_lock(args.archive, args.output)
    else:
        priced = args.mode == "price-grade"
        name = "saigup-priced-lock.json" if priced else "saigup-layout-lock.json"
        grade(args.archive, args.lock_file or ROOT / name, args.output, priced)
