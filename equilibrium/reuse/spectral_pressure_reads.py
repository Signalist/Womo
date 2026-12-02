"""Verify spectral lower and upper bounds at a fixed pressure margin."""

import argparse
from fractions import Fraction as F
from math import ceil, exp, log, sqrt

import numpy as np

from coupled_window import EDGES, MASKS, N, RINGS, WIDTH
from nominal_transverse_flow import CROSS, SAFE, TARGET, check_pressure
from pressure_margin_reads import pressure_from_hit
from pressure_window_reads import ACTIVE_DROP, BETA
from randomized_pressure_reads import AMPLITUDE, save, varying_fixture


def window_block(width):
    rows, columns = np.indices((width, width))
    signs = np.where(rows <= columns, 1, -1)
    shifted = np.vstack((signs[1:], -signs[:1]))
    np.testing.assert_array_equal(signs - shifted, 2*np.eye(width, dtype=int))
    block = signs / sqrt(2)
    left, spectrum, right = np.linalg.svd(block)
    expected = 1 / (sqrt(2) * np.sin((2*np.arange(width) + 1)*np.pi/(2*width)))
    np.testing.assert_allclose(spectrum, sorted(expected, reverse=True), atol=1e-11, rtol=1e-12)
    kappa = spectrum.mean()
    polar = right.T @ left.T
    np.testing.assert_allclose(polar.T @ polar, np.eye(width), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.diag(block @ polar), kappa, atol=1e-12, rtol=0)
    return block, left, spectrum, polar


def dense_family(block, scale, fixture, cut, *, base_hit=F(WIDTH, N), shift=AMPLITUDE):
    center, phi, lateral, cross, left, right = fixture
    accept_pressure = float(pressure_from_hit(BETA * SAFE, ACTIVE_DROP))
    reject_pressure = float(pressure_from_hit(BETA * TARGET, ACTIVE_DROP))
    reject_hit = TARGET + BETA * cut
    pressure, flow, agreement = check_pressure(center, phi, lateral, cross, left, right)
    assert pressure < accept_pressure
    yield (0, "accept", min(center), "0", f"{pressure:.12f}", f"{flow:.12f}", f"{agreement:.2e}")
    _, _, _, polar = block
    for ring_index, ring in enumerate(RINGS):
        for at in range(WIDTH):
            point = list(center)
            changes = [F(round(10**14 * scale * x / sqrt(2)), 10**14) for x in polar[:, at]]
            for j, change in enumerate(changes):
                point[ring[j]] += change
                point[ring[j+WIDTH]] -= change
            assert all(q > max(0, ell) for q, ell in zip(point, lateral, strict=True))
            assert all(sum(point[i] for i in group) == F(1, 2) for group in RINGS)
            index = ring_index * len(ring) + at
            hit = sum(point[i] for i in MASKS[index])
            assert hit > reject_hit and abs(hit - base_hit - shift) < F(1, 10**11)
            distance = sqrt(float(sum((q-q0)**2 for q, q0 in zip(point, center, strict=True))))
            assert abs(distance-scale) < 1e-11
            pressure, flow, agreement = check_pressure(point, phi, lateral, cross, left, right)
            assert pressure > reject_pressure
            yield (1 + ring_index*WIDTH + at, "reject", min(point), f"{distance:.12f}",
                   f"{pressure:.12f}", f"{flow:.12f}", f"{agreement:.2e}")


def spectral_plan(block, sigma, scale):
    _, left, spectrum, _ = block
    allocation = np.ceil(scale * spectrum.mean() * spectrum).astype(int)
    variance = sigma**2 * (left**2) @ (spectrum**2 / allocation)
    return allocation, variance


def budgets(block, distance, cut):
    spectrum = block[2]
    gap = float(TARGET - SAFE - BETA * cut)
    assert TARGET - SAFE - BETA * cut == F(1, 600)
    dimension = N // 2
    error = .1
    divergence = (1 - 2*error) * log((1-error) / error)
    sparse_distance = sqrt(2) * float(AMPLITUDE)
    for relative in (F(1, 3), F(1, 2), F(1)):
        sigma = sparse_distance * float(relative)
        factor = 2*dimension*sigma**2 * divergence
        sparse, dense = ceil(factor/sparse_distance**2), ceil(factor/distance**2)
        numerator = 8 * sigma**2 * log(2*dimension / error) / gap**2
        allocation, variance = spectral_plan(block, sigma, numerator)
        independent_repeats = ceil(numerator * WIDTH / 2)
        union_bound = 2 * len(RINGS) * sum(exp(-gap**2/(8*v)) for v in variance)
        assert union_bound <= error
        assert 2*dimension * exp(-gap**2*independent_repeats/(4*sigma**2*WIDTH)) <= error
        yield (relative, f"{sigma:.12f}", f"{gap:.12f}", f"{spectrum.mean():.9f}",
               sparse, dense, len(RINGS)*int(allocation.sum()), dimension*independent_repeats,
               f"{union_bound:.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare to the archived certificates")
    args = parser.parse_args()
    for width in (2, 4, 8, 16, 32, 64, 128):
        window_block(width)
    block = window_block(WIDTH)
    distance = float(AMPLITUDE) / block[2].mean()
    fixture = varying_fixture()
    phi = fixture[1]
    cut = CROSS * max(sum(phi[i] * phi[j] for i, j in EDGES if (i in mask) != (j in mask)) for mask in MASKS)
    family = save("spectral-family", ("target_window", "label", "min_nominal_flow", "shift_length",
                                     "peak_pressure", "nominal_lateral_flow", "assembly_error"),
                  dense_family(block, distance, fixture, cut), args.verify)
    noise = save("spectral-noise", ("sigma_over_sparse_distance", "sigma", "hit_gap", "mean_singular_value",
                                  "sparse_fixed_lower", "spectral_fixed_lower", "spectral_fixed_upper",
                                  "equal_window_fixed_upper", "spectral_error_bound"),
                 budgets(block, distance, cut), args.verify)
    print(f"Checked {family} pressure cases and {noise} spectral noise budgets.")
