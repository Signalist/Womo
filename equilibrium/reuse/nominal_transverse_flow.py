"""Reproduce pressure witnesses in a network with nominal transverse flow."""

import argparse
import csv
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import numpy as np

from coupled_window import EDGES, MASKS, N, RINGS, SLACK, WIDTH, rivals
from pressure_margin_reads import observe, pressure_from_hit
from pressure_window_reads import ACTIVE_DROP, BETA


OUT = Path(__file__).with_name("nominal-transverse-flow.csv")
CROSS = F(1, 128)
TARGET = (WIDTH + SLACK) / N
SAFE = (WIDTH + SLACK / 2) / N


def check_pressure(point, phi, lateral, cross, left, right):
    """Evaluate the same blocked circuit under unit head and unit inflow."""
    upstream = np.array([q / (1 - v) for q, v in zip(point, phi, strict=True)], dtype=float)
    downstream = np.array([(q - k) / v for q, k, v in zip(point, lateral, phi, strict=True)], dtype=float)
    assert min(upstream) > 0 and min(downstream) > 0
    weakening = np.array([(1 - BETA) * (1 - v) / (1 - (1 - BETA) * v) for v in phi], dtype=float)
    peaks, assembly_errors = [], []
    nominal_transverse = 0.0
    for mask in (frozenset(), *MASKS):
        current = upstream.copy()
        current[list(mask)] *= weakening[list(mask)]
        stiffness = cross + np.diag(current + downstream)
        midpoints = np.linalg.solve(stiffness, current)
        inlet = current * (1 - midpoints)
        head_conductance = inlet.sum()

        flow_stiffness = np.zeros((N + 1, N + 1))
        flow_stiffness[:N, :N] = stiffness
        flow_stiffness[N, :N] = flow_stiffness[:N, N] = -current
        flow_stiffness[N, N] = current.sum()
        source = np.zeros(N + 1)
        source[N] = 1
        solution = np.linalg.solve(flow_stiffness, source)
        pressure = float(1 - ACTIVE_DROP) + float(ACTIVE_DROP) * solution[N]
        disagreement = abs(pressure - (float(1 - ACTIVE_DROP) + float(ACTIVE_DROP) / head_conductance))
        assert disagreement < 1e-10

        hit = sum(point[i] for i in mask)
        base = 1 - BETA * hit
        cut = CROSS * sum(phi[i] * phi[j] for i, j in EDGES if (i in mask) != (j in mask))
        assert float(base) - 1e-12 <= head_conductance <= float(base + BETA**2 * cut) + 1e-12
        if not mask:
            np.testing.assert_allclose(midpoints, np.array(phi, dtype=float), rtol=0, atol=1e-12)
            np.testing.assert_allclose(inlet, np.array(point, dtype=float), rtol=0, atol=1e-12)
            fixed_flow_inlet = current * (solution[N] - solution[:N])
            np.testing.assert_allclose(fixed_flow_inlet, inlet, rtol=0, atol=1e-12)
            assert abs(pressure - 1) < 1e-10
            nominal_transverse = max(abs(midpoints[left] - midpoints[right])) * float(CROSS)
        else:
            peaks.append(pressure)
            assembly_errors.append(disagreement)
    return max(peaks), nominal_transverse, max(assembly_errors)


def verify_trial_energy(phi, lateral):
    for mask in (frozenset(), *MASKS):
        scale = tuple(1 - BETA if i in mask else F(1) for i in range(N))
        trial = tuple(v * w for v, w in zip(phi, scale, strict=True))
        flow_energy = CROSS * sum((trial[i] - trial[j])**2 for i, j in EDGES)
        correction = sum(k * u**2 / v for k, u, v in zip(lateral, trial, phi, strict=True))
        replacement = CROSS * sum(phi[i] * phi[j] * (scale[i] - scale[j])**2 for i, j in EDGES)
        assert flow_energy - correction == replacement


def verify_local_reads(center, phi, lateral, cross, edges, energy_error, reserve, error_limit):
    transfer = (SLACK + N * energy_error / BETA + 1 - reserve) / (2 * N)
    assert transfer == F(97, 9600)
    assert error_limit / WIDTH == F(1, 28800)
    reject_pressure = pressure_from_hit(BETA * TARGET, ACTIVE_DROP)
    checked_pairs = pressure_checks = 0
    for ring in RINGS:
        for raised, lowered in combinations(ring, 2):
            point = list(center)
            point[raised] += transfer
            point[lowered] -= transfer
            assert point[lowered] > max(0, lateral[lowered])
            assert sum(point[i] for i in ring) == F(1, 2)
            witness = next(mask for mask in MASKS if raised in mask and lowered not in mask)
            assert sum(point[i] for i in witness) - energy_error / BETA > TARGET
            checked_pairs += 1
            if raised == ring[0] and lowered - raised in (1, 12, 23, 24, 25, 47):
                pressure, _, _ = check_pressure(point, phi, lateral, cross, *edges)
                assert pressure > float(reject_pressure)
                pressure_checks += 1
    assert (checked_pairs, pressure_checks) == (2256, 12)
    print(f"Checked {checked_pairs} single-branch read witnesses and "
          f"{pressure_checks} dual-assembly pressure profiles.")


def verify_noisy_pressure_pair(center, phi, lateral, cross, edges, cut_error):
    """Construct opposite promised verdicts with a common noisy report."""
    epsilon = F(1, 6400)
    gap = TARGET - SAFE - cut_error / BETA
    ambiguity_threshold = (TARGET - SAFE + cut_error / BETA) / (2 * WIDTH)
    assert ambiguity_threshold < epsilon and 5 * epsilon < gap / 2
    assert gap / 2 - 5 * epsilon == F(1, 19200)
    uninstrumented = RINGS[1]
    target = set(uninstrumented[:WIDTH])
    baseline_shift = (SAFE - F(WIDTH, N)) / WIDTH
    smallest_at_upper_edge = F(1, N) - baseline_shift - 2 * F(1, 6000)
    assert smallest_at_upper_edge > max(lateral)
    passing, rejecting = list(center), list(center)
    for i in uninstrumented:
        sign = 1 if i in target else -1
        passing[i] += sign * baseline_shift
        rejecting[i] = passing[i] + sign * 2 * epsilon
    for state in (passing, rejecting):
        assert all(v > max(0, leakage) for v, leakage in zip(state, lateral, strict=True))
        assert all(sum(state[j] for j in ring) == F(1, 2) for ring in RINGS)
    common = [(a + b) / 2 for a, b in zip(passing, rejecting, strict=True)]
    assert all(abs(q - y) <= epsilon for state in (passing, rejecting)
               for q, y in zip(state, common, strict=True))
    for window in MASKS:
        if window.isdisjoint(uninstrumented):
            assert sum(passing[i] for i in window) == sum(rejecting[i] for i in window)
    hits = [max(sum(state[i] for i in window) for window in MASKS)
            for state in (passing, rejecting)]
    assert hits[0] == SAFE and hits[1] - cut_error / BETA > TARGET
    pressures = [check_pressure(state, phi, lateral, cross, *edges)[0]
                 for state in (passing, rejecting)]
    assert pressures[0] <= float(pressure_from_hit(BETA * SAFE, ACTIVE_DROP))
    assert pressures[1] > float(pressure_from_hit(BETA * TARGET, ACTIVE_DROP))
    print(f"Common noisy report at {epsilon}: peak hits {hits[0]}, {hits[1]}, "
          f"peak pressures {pressures[0]:.10f}, {pressures[1]:.10f}. "
          f"Separation interval ({ambiguity_threshold}, 1/6000).")


def verify_spaced_windows(window):
    """Check which physical reads each reconstructed half-window uses."""
    width, branches = len(window) // 2, len(window)
    identity = np.eye(branches, dtype=int)
    for k in range(1, width + 1):
        anchors = [i * width // k for i in range(k)]
        decoding = {}
        branch_indices = []
        # Last column multiplies the exact regional total.
        columns = k + 2 * (width - k) + 1
        for i, left in enumerate(anchors):
            right = anchors[i + 1] if i + 1 < k else width
            middle = (left + right) // 2
            forward = np.zeros(columns, dtype=int)
            forward[i] = 1
            backward = np.zeros(columns, dtype=int)
            if right == width:
                backward[-1], backward[0] = 1, -1
            else:
                backward[i + 1] = 1
            decoding[left] = forward.copy()
            for j in range(left, middle):
                offset = k + len(branch_indices)
                branch_indices.extend((j, j + width))
                forward[offset:offset + 2] = (-1, 1)
                decoding[j + 1] = forward.copy()
            for j in range(right - 1, middle, -1):
                offset = k + len(branch_indices)
                branch_indices.extend((j, j + width))
                backward[offset:offset + 2] = (1, -1)
                decoding[j] = backward.copy()
        assert len(set(branch_indices)) == len(branch_indices) == 2 * (width - k)
        reports = np.vstack((window[anchors], identity[branch_indices], identity.sum(axis=0)))
        decoder = np.stack([decoding[j] for j in range(width)])
        np.testing.assert_array_equal(decoder @ reports, window[:width])
        assert np.all(abs(decoder[:, :k]).sum(axis=1) == 1)
        assert np.all((decoder[:, -1] == 0) | (decoder[:, -1] == 1))
        max_branch_error = abs(decoder[:, k:-1]).sum(axis=1).max()
        largest_gap = (width + k - 1) // k
        assert max_branch_error == 2 * (largest_gap // 2)
    print(f"Checked all {width} equally spaced window budgets and their error coefficients.")


def verify_mixed_reads():
    """Check the mixed scalar-read frontier using exact integer window rows."""
    size = len(RINGS[0])
    eye = np.eye(size, dtype=int)
    total = eye.sum(axis=0)
    window = np.stack([np.roll((np.arange(size) < WIDTH).astype(int), j)
                       for j in range(size)])
    for k in range(WIDTH + 1):
        if k == 0:
            single = list(range(size - 1))
            branches = np.vstack((eye[single], total - eye[single].sum(axis=0)))
            decoded = np.stack([branches[np.flatnonzero(row)].sum(axis=0)
                                for row in window[:WIDTH]])
        else:
            starts = range(k - 1, WIDTH - 1)
            single = [i for j in starts for i in (j, j + WIDTH)]
            decoded = list(window[:k])
            for j in starts:
                decoded.append(decoded[-1] + eye[j + WIDTH] - eye[j])
        assert len(single) == size - max(1, 2 * k)
        unmeasured = sorted(set(range(size)) - set(single))
        signatures = {tuple(window[:k, i]) for i in unmeasured}
        assert len(signatures) == len(unmeasured) == max(1, 2 * k)
        np.testing.assert_array_equal(decoded, window[:WIDTH])
        np.testing.assert_array_equal(total - decoded, window[WIDTH:])
    verify_spaced_windows(window)
    all_ring_options = [size - max(1, 2 * k) for k in range(WIDTH + 1)]
    minimum = [min(all_ring_options[a] + all_ring_options[b]
                   for a in range(WIDTH + 1) for b in range(WIDTH + 1) if a + b <= k)
               for k in range(2 * WIDTH + 1)]
    assert minimum == [94, *range(93, 46, -2), *range(46, -1, -2)]
    # At the separating noise level both rings must have a window sensor.
    covered = min(all_ring_options[a] + all_ring_options[b]
                  for a in range(1, 12) for b in range(1, 13 - a))
    assert minimum[12] == 71 and covered == 2 * all_ring_options[6] == 72
    print(f"Checked the exact window reconstruction and {len(minimum)} mixed budgets.")


def records(check_local=False):
    center = (F(1, N),) * N
    left, right = np.array(EDGES).T
    cross = np.zeros((N, N))
    cross[left, right] = cross[right, left] = -float(CROSS)
    np.fill_diagonal(cross, 2 * float(CROSS))
    low_pressure = pressure_from_hit(BETA * SAFE, ACTIVE_DROP)
    high_pressure = pressure_from_hit(BETA * TARGET, ACTIVE_DROP)
    for profile, phi in (
        ("equal", (F(1, 2),) * N),
        ("varying", tuple(F(3, 10) + F(min(j, len(ring) - j), 60)
                          for ring in RINGS for j in range(len(ring)))),
    ):
        lateral = [F(0)] * N
        for i, j in EDGES:
            edge_flow = CROSS * (phi[i] - phi[j])
            lateral[i] += edge_flow
            lateral[j] -= edge_flow
        verify_trial_energy(phi, lateral)
        maximum_cut = CROSS * max(sum(phi[i] * phi[j] for i, j in EDGES if (i in mask) != (j in mask))
                                  for mask in MASKS)
        energy_error = BETA**2 * maximum_cut
        floor = max(0, *lateral)
        reserve = N * floor
        adjusted = (SLACK + N * energy_error / BETA) / (1 - reserve)
        assert adjusted < 1 and SAFE + energy_error / BETA < TARGET
        separating_hit = (SAFE + energy_error / BETA + TARGET) / 2
        error_limit = TARGET - separating_hit
        if profile == "varying":
            assert all(phi[i] != phi[j] for i, j in EDGES)
            assert energy_error == F(43, 38400) and adjusted == F(193, 195)
            assert error_limit == F(1, 1200)
            if check_local:
                verify_local_reads(center, phi, lateral, cross, (left, right), energy_error,
                                   reserve, error_limit)
                verify_noisy_pressure_pair(center, phi, lateral, cross, (left, right), energy_error)
        placements = [("uniform", center)]
        placements.extend((policy, tuple(floor + (1 - reserve) * value for value in base))
                          for policy, base in rivals(center, adjusted))
        for policy, point in placements:
            assert all(q > max(0, k) for q, k in zip(point, lateral, strict=True))
            assert all(sum(point[i] for i in ring) == F(1, 2) for ring in RINGS)
            if policy != "uniform":
                assert observe(point, RINGS, 47, policy) == observe(center, RINGS, 47, policy)
            pressure, transverse, agreement = check_pressure(point, phi, lateral, cross, left, right)
            predicted_reject = policy != "uniform"
            if predicted_reject:
                assert pressure > float(high_pressure)
            else:
                assert pressure < float(low_pressure)
            first_half = [sum(point[i] for i in mask) for j, mask in enumerate(MASKS) if j % 48 < 24]
            assert len(first_half) == 48
            peak_hit = max(max(h, F(1, 2) - h) for h in first_half)
            assert peak_hit == max(sum(point[i] for i in mask) for mask in MASKS)
            assert (peak_hit >= TARGET) == predicted_reject
            error = F(9, 10) * error_limit
            if predicted_reject:
                assert peak_hit - error > separating_hit
            else:
                assert peak_hit + error < separating_hit
            expected_flow = float(max(abs(CROSS * (phi[i] - phi[j])) for i, j in EDGES))
            assert abs(transverse - expected_flow) < 1e-12
            yield (profile, adjusted, energy_error, reserve, policy, min(point),
                   f"{pressure:.12f}", f"{transverse:.12f}", f"{agreement:.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare with the archived predictions")
    parser.add_argument("--local-reads", action="store_true", help="Check individual-branch witnesses")
    args = parser.parse_args()
    header = ("midpoint_head_profile", "adjusted_slack", "cut_energy_bound", "flow_reserve",
              "reference_policy", "min_nominal_inlet_flow", "peak_pressure", "nominal_lateral_flow",
              "assembly_error")
    rows = [header, *[tuple(map(str, row)) for row in records(args.local_reads)]]
    if args.local_reads:
        verify_mixed_reads()
    if args.verify:
        with OUT.open(newline="") as stream:
            expected = list(csv.reader(stream))
        assert len(expected) == len(rows) and tuple(expected[0]) == header
        for actual, previous in zip(rows[1:], expected[1:], strict=True):
            assert actual[:6] == tuple(previous[:6])
            np.testing.assert_allclose(list(map(float, actual[6:])), list(map(float, previous[6:])),
                                       atol=2e-11, rtol=0)
    else:
        with OUT.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
    print(f"Checked {len(rows) - 1} pressure profiles and their physical nominal flows.")
