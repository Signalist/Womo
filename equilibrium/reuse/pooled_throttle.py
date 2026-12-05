"""Verify the pressure information supplied by equal-strength pooled throttles."""

import argparse
import csv
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
POOLS = ((1, 1, 0, 1), (1, 0, 1, 1), (0, 1, 1, 1))
REFERENCE_ERROR = Fraction(1, 400)


def matching(bits):
    mates = []
    for k, bit in enumerate(bits):
        a, b, c, d = range(4*k, 4*k+4)
        mates.extend(((a, b), (c, d)) if bit else ((a, d), (b, c)))
    return tuple(mates)


def subsets(n):
    return [tuple(i for i in range(n) if mask & (1 << i)) for mask in range(1 << n)]


def matched_count(mates, selected):
    selected = set(selected)
    return sum(a in selected and b in selected for a, b in mates)


def pressure_from_mass(n, mass):
    return (1 - mass / (6*n)) / (1 - 2*mass / (3*n))


def throttle_masses(weakening):
    unmatched = weakening / (1 - Fraction(4, 15) * weakening)
    matched = weakening / (1 - Fraction(1, 3) * weakening)
    return unmatched, matched


def pressure(n, count, matched, weakening=Fraction(1, 2)):
    single_mass, paired_mass = throttle_masses(weakening)
    mass = (count - 2*matched) * single_mass + 2*matched * paired_mass
    return pressure_from_mass(n, mass)


def exact_separation(a, b):
    return abs(a-b) / (a+b)


def noise_ceiling(n):
    """Largest separation obtainable between any two one-bit neighbors."""
    return exact_separation(pressure(n, n-2, n//2-2), pressure(n, n-2, n//2-1))


def fixed_head(n, mates, selected, weakening, *, return_heads=False):
    upstream = np.ones(n)
    upstream[list(selected)] -= weakening
    laplacian = np.eye(n) - np.full((n, n), 1/n)
    for a, b in mates:
        laplacian[a, a] += 1
        laplacian[b, b] += 1
        laplacian[a, b] -= 1
        laplacian[b, a] -= 1
    middles = np.linalg.solve(np.diag(upstream + 1) + laplacian, upstream)
    incoming = upstream * (1 - middles)
    np.testing.assert_allclose(incoming.sum(), middles.sum(), rtol=1e-12)
    inlet = (n/2) / incoming.sum()
    return (inlet * middles, inlet) if return_heads else inlet


def fixed_flow(n, mates, selected, weakening, *, return_heads=False):
    # Midpoints start at index zero and the source is the last free node.
    # The outlet is ground and absent from the matrix.
    upstream = np.ones(n)
    upstream[list(selected)] -= weakening
    strong = {frozenset(pair) for pair in mates}
    system = np.zeros((n+1, n+1))

    def add_link(i, j, conductance):
        system[i, i] += conductance
        system[j, j] += conductance
        system[i, j] -= conductance
        system[j, i] -= conductance

    for i in range(n):
        add_link(i, n, upstream[i])
        system[i, i] += 1
    for i, j in combinations(range(n), 2):
        add_link(i, j, 1/n + (frozenset((i, j)) in strong))
    supply = np.zeros(n+1)
    supply[-1] = n/2
    p = np.linalg.solve(system, supply)
    np.testing.assert_allclose(p[:-1].sum(), n/2, rtol=1e-12)
    np.testing.assert_allclose(system @ p, supply, atol=1e-12, rtol=0)
    assert np.all((p[:-1] > 0) & (p[:-1] < p[-1]))
    return (p[:-1], p[-1]) if return_heads else p[-1]


def all_probes(m):
    if m < 4:
        return subsets(4*m)
    rng = np.random.default_rng(20261205)
    n = 4*m
    adjacent = [(i, i+1) for i in range(n-1)]
    extra = [tuple(np.flatnonzero(rng.integers(0, 2, size=n))) for _ in range(20)]
    direct = [pool(row) for row in np.eye(m, dtype=int)]
    pooled = [pool(row) for row in POOLS]
    return sorted(set([()] + [(i,) for i in range(n)] + adjacent + extra + direct + pooled))


def pool(row):
    return tuple(port for k, active in enumerate(row) if active for port in (4*k, 4*k+1))


def assay(bits, rows):
    n = 4 * len(bits)
    mates = matching(bits)
    pressures = []
    for row in rows:
        selected = pool(row)
        count = matched_count(mates, selected)
        assert count == sum(bit * active for bit, active in zip(bits, row, strict=True))
        pressures.append(pressure(n, len(selected), count))
    return tuple(pressures)


def verification():
    summary = []
    for m in (1, 2, 4):
        n = 4*m
        patterns = list(product((0, 1), repeat=m))
        probes = all_probes(m)
        low, high = pressure(n, 2, 0), pressure(n, 2, 1)
        cap = (low + high) / 2
        assert low < cap < high
        nominal_singles = {}
        numeric_checks = 0
        for bits in patterns:
            mates = matching(bits)
            for selected in probes:
                p = pressure(n, len(selected), matched_count(mates, selected))
                for independent in (fixed_head, fixed_flow):
                    np.testing.assert_allclose(independent(n, mates, selected, 0.5), float(p),
                                               rtol=1e-12, atol=1e-12)
                    numeric_checks += 1
                if not selected:
                    assert p == 1
            for k, bit in enumerate(bits):
                pairs = ((4*k, 4*k+1), (4*k+1, 4*k+2))
                pair_pressures = [pressure(n, 2, matched_count(mates, s)) for s in pairs]
                assert [p <= cap for p in pair_pressures] == [not bit, bool(bit)]
            for weakening in (0.25, 0.5, 0.75):
                for i in range(n):
                    p = fixed_flow(n, mates, (i,), weakening)
                    np.testing.assert_allclose(p, nominal_singles.setdefault(weakening, p), rtol=1e-12)
                    numeric_checks += 1

        for bits in patterns:
            mates = matching(bits)
            for k, initial in enumerate(bits):
                changed = (*bits[:k], 1-initial, *bits[k+1:])
                other = matching(changed)
                witness = tuple(i for i in range(n) if i not in (4*k+2, 4*k+3))

                def gap(selected):
                    count = len(selected)
                    return exact_separation(pressure(n, count, matched_count(mates, selected)),
                                            pressure(n, count, matched_count(other, selected)))

                assert gap(witness) == noise_ceiling(n)
                if m < 4:
                    assert max(map(gap, probes)) == noise_ceiling(n)

        summary.append((n, len(patterns), len(probes), numeric_checks, low, high, cap,
                        high-low, noise_ceiling(n), int(REFERENCE_ERROR >= noise_ceiling(n))))
    return summary


def write(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            writer.writerow(f"{float(v):.12f}" if isinstance(v, Fraction) else v for v in row)


def run(out):
    write(out / "pooled-throttle-verification.csv", "ports worlds subset_probes independent_solve_checks "
          "pair_pass_pressure pair_fail_pressure common_cap decision_pressure_gap any_probe_noise_ceiling "
          "quarter_percent_universal_collision", verification())

    patterns = list(product((0, 1), repeat=4))
    rows, information = [], []
    for name, queries in (("single-block", np.eye(4, dtype=int)), ("pooled", POOLS)):
        traces = {bits: assay(bits, queries) for bits in patterns}
        assert len(set(traces.values())) == len(patterns)
        for bits in patterns:
            for i, (row, p) in enumerate(zip(queries, traces[bits], strict=True), 1):
                rows.append((name, "".join(map(str, bits)), i, len(pool(row)), str(p), p))
        smallest, a, b = min((max(exact_separation(x, y) for x, y in zip(traces[a], traces[b], strict=True)),
                              a, b) for a, b in combinations(patterns, 2))
        switches = sum(len(pool(row)) for row in queries)
        information.append((name, len(queries), switches, smallest, "".join(map(str, a)), "".join(map(str, b)),
                            int(REFERENCE_ERROR >= smallest)))
    write(out / "pooled-throttle-transcripts.csv", "probe_design world probe throttled_ports exact_pressure pressure", rows)
    write(out / "pooled-throttle-noise.csv", "probe_design pressure_reads total_valve_throttles "
          "first_collision_relative_error world_a world_b collision_at_quarter_percent", information)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    run(parser.parse_args().output)
