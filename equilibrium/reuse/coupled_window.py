"""Check pressure certificates in a window network with transverse flow."""

import argparse
import csv
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from pressure_margin_reads import POLICIES, null_direction, observe, pressure_from_hit
from pressure_window_reads import ACTIVE_DROP, BETA, block_pairs, cyclic_window


OUT = Path(__file__).with_name("coupled-window.csv")
N, WIDTH = 96, 24
RINGS = [tuple(range(48)), tuple(range(48, N))]
EDGES = [(i, ring[(j + 1) % len(ring)]) for ring in RINGS for j, i in enumerate(ring)]
MASKS = [cyclic_window(ring, j, WIDTH) for ring in RINGS for j in range(len(ring))]
SLACK = F(3, 4)


def pressures(point, cross, left, right):
    """Independently assemble unit-head and unit-flow nodal systems."""
    conductance = np.array(point, dtype=float)
    outlet = 2 * conductance
    same_head = float(1 - BETA) / float(1 + BETA)
    results, transverse, deviations = [], [], []
    for mask in [frozenset(), *MASKS]:
        inlet = 2 * conductance.copy()
        inlet[list(mask)] *= same_head
        fixed = cross + np.diag(inlet + outlet)
        u = np.linalg.solve(fixed, inlet)
        rates = inlet * (1 - u)
        g = rates.sum()
        if not mask:
            np.testing.assert_allclose(u, .5, atol=1e-12, rtol=0)
            np.testing.assert_allclose(rates, conductance, atol=1e-12, rtol=0)
        free = np.zeros((N + 1, N + 1))
        free[:N, :N] = fixed
        free[N, :N] = free[:N, N] = -inlet
        free[N, N] = inlet.sum()
        force = np.zeros(N + 1)
        force[N] = 1
        flow_solution = np.linalg.solve(free, force)
        scale = float(ACTIVE_DROP)
        head_pressure = 1 - scale + scale / g
        flow_pressure = 1 - scale + scale * flow_solution[N]
        assert abs(head_pressure - flow_pressure) < 1e-10
        hit = sum(point[i] for i in mask)
        original = 1 - BETA * hit
        cut = sum((i in mask) != (j in mask) for i, j in EDGES)
        bound = float(original) + cut * float(BETA)**2 * (-cross[left[0], right[0]]) / 4
        assert float(original) - 1e-12 <= g <= bound + 1e-12
        results.append(flow_pressure)
        transverse.append(max(abs(u[left] - u[right]) * -cross[left, right]))
        deviations.append(float(pressure_from_hit(BETA * hit, ACTIVE_DROP)) - flow_pressure)
    return max(results[1:]), max(transverse[1:]), max(deviations[1:])


def rivals(center, delta):
    pairs = block_pairs(RINGS, WIDTH, delta)
    assert len(pairs) == N // 2
    scale = (1 + delta) / (2 * N)
    for policy in POLICIES:
        rows, replies = observe(center, RINGS, len(pairs) - 1, policy)
        contrasts = [[sum(row[i] for i in plus) - sum(row[i] for i in minus)
                      for plus, minus in pairs] for row in rows]
        values = null_direction(contrasts, tuple(range(len(pairs))))
        magnitude = max(abs(v) for v in values.values())
        direction = [F(0)] * N
        for j, value in values.items():
            for i in pairs[j][0]:
                direction[i] = value / magnitude
            for i in pairs[j][1]:
                direction[i] = -value / magnitude
        step = max((sum(direction[i] for i in mask) for mask in MASKS), key=abs)
        assert abs(step) >= 1
        sign = 1 if step > 0 else -1
        point = tuple(p + sign * scale * v for p, v in zip(center, direction, strict=True))
        assert min(point) > 0
        assert observe(point, RINGS, len(pairs) - 1, policy) == (rows, replies)
        yield policy, point


def records():
    center = (F(1, N),) * N
    left, right = np.array(EDGES).T
    threshold = (WIDTH + SLACK) / N
    passing = (WIDTH + SLACK / 2) / N
    pressure_low = pressure_from_hit(BETA * passing, ACTIVE_DROP)
    pressure_high = pressure_from_hit(BETA * threshold, ACTIVE_DROP)
    assert all(sum((i in mask) != (j in mask) for i, j in EDGES) == 2 for mask in MASKS)
    for transverse in (F(0), F(1, 256), F(1, 128), F(1, 96), F(1, 64)):
        cut_bound = 2 * transverse * BETA**2 / 4
        delta = SLACK + N * cut_bound / BETA
        cross = np.zeros((N, N))
        cross[left, right] = cross[right, left] = -float(transverse)
        np.fill_diagonal(cross, 2 * float(transverse))
        profiles = [("uniform", center)]
        if delta < 1:
            assert passing + cut_bound / BETA < threshold
            profiles.extend(rivals(center, delta))
        for name, point in profiles:
            p, current, impact = pressures(point, cross, left, right)
            if name == "uniform":
                assert p <= float(pressure_low)
            else:
                assert p >= float(pressure_high)
            if transverse:
                assert current > 0 and impact > 0
            else:
                assert current == 0 and abs(impact) < 1e-12
            first_half = [sum(point[i] for i in mask) for j, mask in enumerate(MASKS) if j % 48 < 24]
            assert len(first_half) == 48
            max_share = max(max(h, F(1, 2) - h) for h in first_half)
            assert (max_share >= threshold) == (name != "uniform")
            yield (transverse, delta, name, f"{p:.12f}", f"{current:.12f}", f"{impact:.12f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare with the archived pressure checks")
    args = parser.parse_args()
    header = ("edge_conductance", "adjusted_slack", "reference_policy", "pressure", "max_transverse_flow",
              "max_pressure_drop_from_crosslinks")
    rows = [header, *[tuple(map(str, row)) for row in records()]]
    if args.verify:
        with OUT.open(newline="") as stream:
            expected = list(csv.reader(stream))
        assert len(expected) == len(rows) and tuple(expected[0]) == header
        for actual, reference in zip(rows[1:], expected[1:], strict=True):
            assert actual[:3] == tuple(reference[:3])
            np.testing.assert_allclose(list(map(float, actual[3:])), list(map(float, reference[3:])),
                                       atol=2e-11, rtol=0)
    else:
        with OUT.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
    print(f"Checked {len(rows) - 1} connected-network pressure paths.")
