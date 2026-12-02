"""Verify physical witnesses and noise budgets for randomized pressure queries."""

import argparse
import csv
from fractions import Fraction as F
from math import ceil, log, sqrt
from pathlib import Path
from random import Random

import numpy as np

from coupled_window import EDGES, MASKS, N, RINGS, WIDTH
from nominal_transverse_flow import CROSS, SAFE, TARGET, check_pressure
from pressure_margin_reads import pressure_from_hit
from pressure_window_reads import ACTIVE_DROP, BETA


HERE = Path(__file__).parent
AMPLITUDE = F(97, 100) / N


def varying_fixture():
    center = (F(1, N),) * N
    phi = tuple(F(3, 10) + F(min(j, len(ring) - j), 60) for ring in RINGS for j in range(len(ring)))
    lateral = [F(0)] * N
    cross = np.zeros((N, N))
    for i, j in EDGES:
        flow = CROSS * (phi[i] - phi[j])
        lateral[i] += flow
        lateral[j] -= flow
        cross[i, i] += float(CROSS)
        cross[j, j] += float(CROSS)
        cross[i, j] = cross[j, i] = -float(CROSS)
    left, right = np.array(EDGES).T
    return center, phi, lateral, cross, left, right


def physical_family():
    center, phi, lateral, cross, left, right = varying_fixture()
    pairs = [(ring[j], ring[j+WIDTH]) for ring in RINGS for j in range(WIDTH)]
    contrasts = np.zeros((N, len(pairs)), dtype=int)
    for column, (i, j) in enumerate(pairs):
        contrasts[i, column], contrasts[j, column] = 1, -1
    np.testing.assert_array_equal(contrasts.T @ contrasts, 2*np.eye(len(pairs), dtype=int))

    half_masks = [mask for i, mask in enumerate(MASKS) if i % (2*WIDTH) < WIDTH]
    mask_rows = np.array([[int(j in mask) for j in range(N)] for mask in half_masks])
    basis = mask_rows @ contrasts
    for ring in range(len(RINGS)):
        start, stop = ring*WIDTH, (ring+1)*WIDTH
        block = basis[start:stop, start:stop]
        np.testing.assert_array_equal(block[:-1] - block[1:], 2*np.eye(WIDTH, dtype=int)[:-1])
        assert abs(block[-1, -1]) == 1
    rng = Random(719)
    weights = [rng.randrange(-10000, 10001) for _ in half_masks]
    assert weights[-1] != 0
    baseline_read = F(WIDTH, N) * sum(weights)
    lower = float(pressure_from_hit(BETA * SAFE, ACTIVE_DROP))
    upper = float(pressure_from_hit(BETA * TARGET, ACTIVE_DROP))

    for index in range(-1, len(pairs)):
        point = center if index < 0 else tuple(q + AMPLITUDE*int(v)
                                                for q, v in zip(center, contrasts[:, index], strict=True))
        assert all(q > max(0, ell) for q, ell in zip(point, lateral, strict=True))
        assert all(sum(point[i] for i in ring) == F(1, 2) for ring in RINGS)
        pressure, lateral_flow, assembly_error = check_pressure(point, phi, lateral, cross, left, right)
        if index < 0:
            assert pressure < lower
        else:
            assert pressure > upper and sum((q - q0)**2 for q, q0 in zip(point, center, strict=True)) == 2*AMPLITUDE**2
        shares = [sum(point[i] for i in mask) for mask in half_masks]
        reading = sum(w*h for w, h in zip(weights, shares, strict=True))
        if index < 0:
            assert reading == baseline_read
            reads = 1
        else:
            assert reading != baseline_read
            subtotal = sum(w*h for w, h in zip(weights[:-1], shares[:-1], strict=True))
            assert (reading - subtotal) / weights[-1] == shares[-1]
            reads = len(weights)
        yield (index + 1, "accept" if index < 0 else "reject", min(point), reads,
               f"{pressure:.12f}", f"{lateral_flow:.12f}", f"{assembly_error:.2e}")


def noise_budget():
    dimension = N // 2
    error = F(1, 10)
    divergence = float(1 - 2*error) * log(float((1-error) / error))
    distance = sqrt(2) * float(AMPLITUDE)
    for relative in (F(1, 3), F(1, 2), F(1)):
        lower = float(2 * dimension * relative**2) * divergence
        yield (dimension, error, f"{distance:.12f}", relative, f"{distance*relative:.12f}",
               f"{divergence:.12f}", f"{lower:.9f}", ceil(lower))


def save(name, header, records, verify):
    path = HERE / f"randomized-pressure-{name}.csv"
    rows = [header, *[tuple(map(str, data)) for data in records]]
    if verify:
        with path.open(newline="") as stream:
            previous = list(csv.reader(stream))
        assert len(previous) == len(rows) and tuple(previous[0]) == header
        for actual, old in zip(rows[1:], previous[1:], strict=True):
            if name.endswith("family"):
                exact_columns = 4 if name == "family" else 2
                assert actual[:exact_columns] == tuple(old[:exact_columns])
                current = [float(F(value)) for value in actual[exact_columns:]]
                reference = [float(F(value)) for value in old[exact_columns:]]
                np.testing.assert_allclose(current, reference, atol=2e-11, rtol=0)
            else:
                assert actual == tuple(old)
    else:
        with path.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
    return len(rows) - 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare to the archived certificates")
    args = parser.parse_args()
    checked = save("family", ("contrast", "label", "min_nominal_flow", "example_exact_reads", "peak_pressure",
                             "nominal_lateral_flow", "assembly_error"), physical_family(), args.verify)
    budgets = save("noise", ("dimension", "max_error_probability", "alternative_distance", "sigma_over_distance",
                             "sigma", "binary_kl", "read_lower_bound", "integer_fixed_budget_lower"),
                   noise_budget(), args.verify)
    print(f"Checked {checked} physical pressure cases and {budgets} Gaussian noise budgets.")
