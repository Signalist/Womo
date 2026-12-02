"""Audit finite-catalogue calibration from incomplete, randomized flow surveys."""

import argparse
from functools import partial
from math import comb
from pathlib import Path

import numpy as np

from aquifer_commission import plates
from paid_split import KINDS, TARGETS, Record, layout_actions, path_table
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, FREE, SINGLE, flow, write_rows
from spe10_commission import (
    M,
    PLATES,
    SEGMENTS,
    TRAIN,
    assemble_plate,
    choose,
    fields,
    inputs_for,
    network,
)
from commission_information import placement_value


N = len(TRAIN)
CHECKS = (4, 8, 12, 16, 20, 22, 23, 24)
TAIL_DENOMINATOR = 20 * 2 * (M - 1) * 10 * len(CHECKS)
REGRET_LIMIT = 0.345
SEEDS = 16


def hypergeometric_intervals(n):
    """Invert the equal-tailed tests with exact integer masses."""
    denominator = comb(N, n)

    def ways(k, s):
        return comb(s, k) * comb(N - s, n - k) if 0 <= k <= s and 0 <= n - k <= N - s else 0

    mass = [[ways(k, s) for k in range(n + 1)] for s in range(N + 1)]
    assert all(sum(row) == denominator for row in mass)
    lower, upper = [], []
    for k in range(n + 1):
        eligible = [
            s
            for s in range(k, k + N - n + 1)
            if min(sum(mass[s][: k + 1]), sum(mass[s][k:])) * TAIL_DENOMINATOR > denominator
        ]
        assert eligible and eligible == list(range(min(eligible), max(eligible) + 1))
        lower.append(min(eligible))
        upper.append(max(eligible))
    for s, row in enumerate(mass):
        omitted = sum(weight for k, weight in enumerate(row) if not lower[k] <= s <= upper[k])
        assert omitted * TAIL_DENOMINATOR <= 2 * denominator
    return np.array(lower), np.array(upper)


def possible_features():
    mask = np.ones((M - 1, 10), dtype=bool)
    for j in TARGETS:
        for p in (FREE, SINGLE, DOUBLE):
            for k in (FREE, SINGLE, DOUBLE):
                action = 1 + 3 * p + k
                if (p, k) in ((FREE, FREE), (FREE, DOUBLE), (DOUBLE, FREE)):
                    mask[j, action] = False
                if j + 1 < max(1, p) or j + 1 + max(1, k) > M:
                    mask[j, action] = False
    return mask


def exact_features(q, ratios):
    masses = q[:, :-1] + q[:, 1:]
    low, high = Record(q, q, masses, masses, ratios).indicators()
    np.testing.assert_array_equal(low, high)
    return low


def certificates(observed, n, exact_ci, active):
    ranges = (
        ("count-only", observed, observed + N - n),
        ("hypergeom", exact_ci[0][observed], exact_ci[1][observed]),
    )
    checked = {}
    for rule, low, high in ranges:
        lower = np.where(active, low, 0)
        upper = np.where(active, high, 0)
        key = (lower.tobytes(), upper.tobytes())
        if key not in checked:
            layout = choose(path_table(lower + upper), 2 * N, KINDS)
            incumbent = layout_actions(layout)
            upper[TARGETS, incumbent] = lower[TARGETS, incumbent]
            attractive = path_table(upper)
            rival = choose(attractive, N, KINDS)
            gap = placement_value(attractive, rival, N) - placement_value(path_table(lower), layout, N)
            assert gap >= 0
            checked[key] = layout, gap / (2 * N)
        yield rule, *checked[key]


def panel(archive):
    raw = fields(archive)
    for plate in PLATES:
        yield "SPE10", plate[0], partial(network, raw, plate)
    for site, name, gx, gy in plates():
        yield site, name, partial(assemble_plate, gx, gy)


def audit(archive, output):
    ci = {n: hypergeometric_intervals(n) for n in CHECKS}
    rng = np.random.default_rng(20261202)
    active = possible_features()
    ports = [inputs_for(seg) for seg in SEGMENTS]
    rows = []
    for site, section, make in panel(archive):
        qs, ps = [], []
        for banks in TRAIN:
            net = make(banks)
            p, q = flow(net)
            qs.append(q)
            ps.append(p / net[-1])
        qs, ps = np.array(qs), np.array(ps)
        all_features = exact_features(qs, ps)
        assert not all_features[:, ~active].any()
        local = []
        for seg, indices in zip(SEGMENTS, ports, strict=True):
            partial_q = np.full(qs.shape, np.nan)
            partial_q[:, indices] = qs[:, indices]
            observed = exact_features(partial_q, ps)[:, seg]
            np.testing.assert_array_equal(observed, all_features[:, seg])
            local.append(observed)
        truth = path_table(all_features.sum(axis=0))
        best = placement_value(truth, choose(truth, N, KINDS), N)

        # Evaluate all registered looks even after the stop, so the realized
        # familywise coverage can be checked against the complete panel.
        memo = {}
        for trial in range(SEEDS):
            order = [rng.permutation(N) for _ in SEGMENTS]
            for sample_type, schedule in (("full", [order[0]] * 3), ("segmented", order)):
                stopped = set()
                for n in CHECKS:
                    history = np.concatenate(
                        [x[p[:n]].sum(axis=0) for x, p in zip(local, schedule, strict=True)], axis=0
                    )
                    measures = np.zeros((N, M), dtype=bool)
                    for permutation, indices in zip(schedule, ports, strict=True):
                        measures[np.ix_(permutation[:n], indices)] = True
                    charge = int(measures.sum() + measures.any(axis=1).sum())
                    assert charge == n * (M + 1) if sample_type == "full" else charge <= N * (M + 1)
                    true_counts = all_features.sum(axis=0)
                    cover = bool(
                        ((ci[n][0][history] <= true_counts) & (true_counts <= ci[n][1][history])).all()
                    )
                    cache_key = (n, history.tobytes())
                    if cache_key not in memo:
                        memo[cache_key] = tuple(certificates(history, n, ci[n], active))
                    for method, layout, regret_bound in memo[cache_key]:
                        actual = (best - placement_value(truth, layout, N)) / (2 * N)
                        assert actual >= 0
                        if method == "count-only" or cover:
                            assert actual <= regret_bound
                        selected = method not in stopped and regret_bound <= REGRET_LIMIT
                        if selected:
                            stopped.add(method)
                        rows.append(
                            (
                                site,
                                section,
                                trial,
                                sample_type,
                                n,
                                charge,
                                method,
                                regret_bound,
                                actual,
                                int(cover),
                                int(selected),
                            )
                        )
                assert len(stopped) == 2
    write_rows(
        output,
        "site section trial survey observations_per_segment commissioning_reports certificate regret_bound actual_regret hypergeom_coverage stopped",
        rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "commission-sample.csv")
    args = parser.parse_args()
    audit(args.archive, args.output)
