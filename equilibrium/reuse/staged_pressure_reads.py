"""Check near-threshold pressure witnesses and a nested Gaussian read plan."""

import argparse
from fractions import Fraction as F
from math import ceil, erfc, log, sqrt
from statistics import NormalDist

import numpy as np

from coupled_window import EDGES, MASKS, N, RINGS, WIDTH
from nominal_transverse_flow import CROSS, SAFE, TARGET
from pressure_window_reads import BETA
from randomized_pressure_reads import AMPLITUDE, save, varying_fixture
from spectral_pressure_reads import dense_family, spectral_plan, window_block


NEAR_SHIFT = F(119, 200) / N
ERROR = 0.1
CONTINUE_TARGETS = (.001, .005, .01, .025, .05, .1)
NORMAL = NormalDist()


def passing_fixture(fixture):
    center, *parameters = fixture
    point = list(center)
    offset = SAFE - F(WIDTH, N)
    for ring in RINGS:
        point[ring[WIDTH-1]] += offset
        point[ring[-1]] -= offset
    for i, mask in enumerate(MASKS):
        expected = SAFE if i % (2*WIDTH) < WIDTH else F(1, 2) - SAFE
        assert sum(point[j] for j in mask) == expected
    return (point, *parameters)


def tail(z):
    return .5 * erfc(z/sqrt(2))


def total_within(block, sigma, gap, error):
    sides = 2 * len(RINGS)
    z = NORMAL.inv_cdf(1-error/(2*(N//2)))
    repeats, variance = spectral_plan(block, sigma, (2*sigma*z/gap)**2)
    bound = sides * sum(tail((gap/2)/sqrt(v)) for v in variance)
    assert bound <= error * (1+1e-12)
    return repeats, bound


def staged_bounds(block, cut, near_distance):
    gap = float(TARGET - SAFE - BETA * cut)
    uniform_gap = float(TARGET - F(WIDTH, N))
    sides = 2 * len(RINGS)
    dimension = N // 2
    first_risk = ERROR / 2
    z_first = NORMAL.inv_cdf(1-first_risk)
    divergence = (1 - 2*ERROR)*log((1-ERROR)/ERROR)
    for relative in (F(1, 3), F(1, 2), F(1)):
        sigma = sqrt(2)*float(AMPLITUDE)*float(relative)
        near_lower = 2*dimension*sigma**2*divergence/near_distance**2
        one, one_error = total_within(block, sigma, gap, ERROR)
        final, final_error = total_within(block, sigma, gap, ERROR-first_risk)
        outcomes = []
        for target in CONTINUE_TARGETS:
            z_continue = NORMAL.inv_cdf(1-target/(2*dimension))
            first, variance = spectral_plan(block, sigma, (sigma*(z_first+z_continue)/uniform_gap)**2)
            assert np.all(first <= final)
            buffer = z_first*sqrt(max(variance))
            early_error = tail(buffer/sqrt(max(variance)))
            assert early_error + final_error <= ERROR * (1+1e-12)
            continuation = sides*sum(tail((uniform_gap-buffer)/sqrt(v)) for v in variance)
            assert continuation <= target * (1+1e-12)
            first_count = len(RINGS)*int(first.sum())
            final_count = len(RINGS)*int(final.sum())
            expected = first_count + continuation*(final_count-first_count)
            outcomes.append((expected, target, first_count, final_count, continuation, early_error+final_error))
        expected, target, first_count, final_count, continuation, error_bound = min(outcomes)
        yield (relative, f"{sigma:.12f}", f"{near_lower:.8f}", ceil(near_lower),
               len(RINGS)*int(one.sum()), f"{one_error:.9f}", first_count, final_count,
               f"{target:.6f}", f"{continuation:.9f}", f"{error_bound:.9f}", f"{expected:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare with the archived certificates")
    args = parser.parse_args()
    fixture = varying_fixture()
    phi = fixture[1]
    cut = CROSS * max(sum(phi[i]*phi[j] for i, j in EDGES if (i in mask) != (j in mask)) for mask in MASKS)
    assert SAFE + NEAR_SHIFT > TARGET + BETA*cut
    block = window_block(WIDTH)
    distance = float(NEAR_SHIFT) / block[2].mean()
    family = save("near-threshold-family", ("target_window", "label", "min_nominal_flow",
                  "shift_length", "peak_pressure", "nominal_lateral_flow", "assembly_error"),
                  dense_family(block, distance, passing_fixture(fixture), cut,
                               base_hit=SAFE, shift=NEAR_SHIFT), args.verify)
    budgets = save("staged-noise", ("sigma_over_sparse_distance", "sigma", "near_expected_lower",
                  "near_fixed_lower", "single_stage_fixed_upper", "single_stage_error_bound",
                  "early_batch_reads", "staged_fixed_upper", "uniform_continue_target",
                  "uniform_continue_bound", "staged_error_bound", "uniform_expected_upper"),
                  staged_bounds(block, cut, distance), args.verify)
    print(f"Checked {family} physical states and {budgets} staged Gaussian bounds.")
