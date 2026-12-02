"""Check pressure-cap decisions from contiguous overlapping group measurements."""

import argparse
import csv
from fractions import Fraction as F
from math import ceil, floor
from pathlib import Path

from pressure_margin_reads import CASES, OUT as MARGINS, POLICIES, interval_screen
from pressure_margin_reads import observe, solve_pressure, sparse_replay


OUT = Path(__file__).with_name("pressure-cap-cover.csv")


def cover(regions, masses, beta, span, high, promised):
    pools = []
    for region, mass in zip(regions, masses, strict=True):
        n = len(region)
        limit = high * n / (beta * mass)
        length = min(n, ceil(limit) - 1 if promised else floor(limit))
        if length == n:
            pools.append(frozenset(region))
            continue
        length = max(span, length)
        stride = length - span + 1
        for start in range(0, n, stride):
            pools.append(frozenset(region[(start + i) % n] for i in range(length)))
    return pools


def decide(read, known, pools, masks, beta, low, high, *, immediate=False):
    queried = dict(known)
    unresolved = set(masks)
    promised = low < high

    def mass(group):
        if group not in queried:
            queried[group] = read(group)
        return queried[group]

    for pool in pools:
        upper = beta * mass(pool)
        contained = [mask for mask in masks if mask in unresolved and mask <= pool]
        if upper < high or (not promised and upper <= high):
            unresolved.difference_update(contained)
        elif immediate:
            if any(beta * mass(mask) > low for mask in contained):
                return "fail", len(queried) - len(known)
            unresolved.difference_update(contained)
        if not unresolved:
            return "pass", len(queried) - len(known)
    for mask in masks:
        if mask in unresolved and beta * mass(mask) > low:
            return "fail", len(queried) - len(known)
    return "pass", len(queried) - len(known)


def direct_masks(read, masks, sizes, masses, beta, low):
    reads = 0
    first = 0
    for n, mass in zip(sizes, masses, strict=True):
        assert n % 2 == 0
        matching_masses = [F(0), F(0)]
        for i, mask in enumerate(masks[first:first + n - 2]):
            value = read(mask)
            reads += 1
            if beta * value > low:
                return "fail", reads
            matching_masses[i % 2] += value
        if any(beta * (mass - partial) > low for partial in matching_masses):
            return "fail", reads
        first += n
    return "pass", reads


def results():
    with MARGINS.open(newline="") as stream:
        prior = [r for r in csv.DictReader(stream) if r["network"] == "overlap"]
    _, sizes, masses, strengths, budgets, span, lam = CASES[1]
    beta = strengths[0]
    assert len(set(strengths)) == 1
    regions = [tuple(range(sum(sizes[:i]), sum(sizes[:i + 1]))) for i in range(len(sizes))]
    n = sum(sizes)
    center = [mass / len(group) for group, mass in zip(regions, masses, strict=True)
              for _ in group]
    known = dict(zip(map(frozenset, regions), masses, strict=True))
    group_rows = [[int(i in group) for i in range(n)] for group in regions]
    masks = [frozenset(region[(start + i) % len(region)] for i in range(span))
             for region in regions for start in range(len(region))]
    catalogue = [(mask, beta) for mask in masks]
    for budget in budgets:
        archived = [r for r in prior if int(r["budget"]) == budget]
        assert tuple(r["policy"] for r in archived) == POLICIES
        cap = F(archived[0]["cap"])
        margin = F(archived[0]["margin"])
        if budget == 8:
            for tolerance, threshold, above in (
                    (F(1, 10), cap, False),
                    (F(18, 100), cap + margin, False),
                    (F(19, 100), cap + margin, True)):
                big, small = (1 + tolerance) ** 4, (1 - tolerance) ** 4
                extreme = [mass * (big if i < span else small) /
                           (span * big + (size - span) * small)
                           for size, mass in zip(sizes, masses, strict=True) for i in range(size)]
                assert (solve_pressure(extreme, catalogue, lam) > threshold) == above
        profiles = [("uniform", center, F(archived[0]["center_pressure"]))]
        for record in archived:
            policy = record["policy"]
            rows, _ = observe(center, regions, budget, policy)
            sparse = sparse_replay(center, group_rows + rows)
            mix = F(record["mix"])
            point = [mix * p + (1 - mix) * q for p, q in zip(center, sparse, strict=True)]
            profiles.append((policy, point, F(record["witness_pressure"])))

        for promised in (False, True):
            band = margin if promised else F(0)
            low = 1 - lam / (cap - band - 1 + lam)
            high = 1 - lam / (cap + band - 1 + lam)
            pools = cover(regions, masses, beta, span, high, promised)
            assert all(any(mask <= pool for pool in pools) for mask in masks)
            lower_bound = sum(ceil(beta * mass / high) - 1 for mass in masses)
            support_budget = len(masses) + lower_bound - 1
            # The small allocation problem has its minimum at one of these counts.
            sparse_hit = min(max(beta * masses[0] / left, beta * masses[1] / right)
                             for left in range(1, len(regions[0]) + 1)
                             for right in range(1, len(regions[1]) + 1)
                             if left + right <= support_budget)
            assert sparse_hit > high >= beta * span / n
            mix = (sparse_hit - high) / (2 * (sparse_hit - beta * span / n))
            for policy in POLICIES:
                rows, replies = observe(center, regions, lower_bound - 1, policy)
                sparse = sparse_replay(center, group_rows + rows)
                rival = [mix * p + (1 - mix) * q for p, q in zip(center, sparse, strict=True)]
                assert observe(rival, regions, lower_bound - 1, policy) == (rows, replies)
                assert solve_pressure(rival, catalogue, lam) > cap + band

            noise_radius = min(high / beta - sum(center[i] for i in pool)
                               for pool in pools) / 2
            assert noise_radius > 0
            test_error = F(9, 10) * noise_radius
            assert all(beta * (sum(center[i] for i in pool) + 2 * test_error) < high
                       for pool in pools)
            for policy, point, archived_pressure in profiles:
                pressure = solve_pressure(point, catalogue, lam)
                assert pressure == archived_pressure
                if promised:
                    assert pressure <= cap - margin or pressure >= cap + margin
                def read(group):
                    return sum(point[i] for i in group)

                decision, read_count = decide(read, known, pools, masks, beta, low, high)
                immediate_decision, immediate_reads = decide(
                    read, known, pools, masks, beta, low, high, immediate=True)
                direct_decision, direct_reads = direct_masks(read, masks, sizes, masses, beta, low)
                left, right, bisect_reads = interval_screen(
                    point, regions, masses, catalogue, lam, margin, cap, promised=promised)
                assert left <= pressure <= right
                assert (decision == "fail") == (pressure > cap)
                assert direct_decision == immediate_decision == decision
                if decision == "fail":
                    assert left > cap - band
                else:
                    assert right < cap + band
                if policy == "uniform":
                    assert immediate_reads == read_count == len(pools) and read_count >= lower_bound
                yield (budget, "margin" if promised else "exact", policy, cap, band,
                       lower_bound, len(pools), read_count, immediate_reads, bisect_reads,
                       direct_reads, n - len(regions), noise_radius if policy == "uniform" else "",
                       decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare with the archived table")
    args = parser.parse_args()
    header = ("original_budget", "task", "profile", "cap", "band", "uniform_lower_bound",
              "pools", "cover_reads", "immediate_reads", "bisect_reads", "direct_mask_reads", "full_reads",
              "uniform_noise_radius", "decision")
    rows = [header] + [tuple(map(str, row)) for row in results()]
    if args.verify:
        with OUT.open(newline="") as stream:
            assert rows == [tuple(row) for row in csv.reader(stream)]
    else:
        with OUT.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
    print(f"Checked {len(rows) - 1} exact pressure decisions from contiguous cover measurements.")
