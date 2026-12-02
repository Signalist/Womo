"""Verify finite-margin pressure decisions on exact parallel hydraulic networks."""

import argparse
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random


F = Fraction
OUT = Path(__file__).with_name("pressure-margin-reads.csv")
CASES = (
    ("single", (32,), (F(1),), (F(1, 2),), (3, 7, 11), 1, F(1)),
    ("overlap", (48, 48), (F(1, 2), F(1, 2)), (F(1, 2), F(1, 2)),
     (4, 8, 12), 2, F(3, 4)),
    ("unequal", (20, 28), (F(2, 5), F(3, 5)), (F(2, 5), F(3, 5)),
     (3, 6, 9), 2, F(2, 3)),
)
POLICIES = ("coordinates", "repeat", "signed", "prefix")


def dot(row, point):
    return sum(value * share for value, share in zip(row, point, strict=True))


def observe(point, regions, budget, policy):
    """Return actual chosen rows and replies, including adaptive choices."""
    n = len(point)
    rows = []
    replies = []
    for step in range(budget):
        previous = replies[-1] if replies else F(0)
        if policy == "coordinates":
            row = tuple(int(i == step) for i in range(n))
        elif policy == "repeat":
            row = (1, -2) + (0,) * (n - 2)
        elif policy == "signed":
            rng = Random(53 * step + previous.numerator)
            row = tuple(rng.randrange(-3, 4) for _ in range(n))
        else:
            group = regions[(step + int(previous > F(1, 4))) % len(regions)]
            width = (len(group) * (step + 1)) // (budget + 1)
            row = tuple(int(i in group[:width]) for i in range(n))
        rows.append(row)
        replies.append(dot(row, point))
    return rows, replies


def null_direction(rows, active):
    """Find an exact dependence among the listed columns."""
    reduced = [[F(row[i]) for i in active] for row in rows]
    pivots = []
    for col in range(len(active)):
        first_free = len(pivots)
        pivot = next((r for r in range(first_free, len(rows)) if reduced[r][col]), None)
        if pivot is None:
            direction = {active[col]: F(1)}
            direction.update(
                (active[c], -reduced[r][col])
                for r, c in enumerate(pivots) if reduced[r][col]
            )
            return direction
        reduced[first_free], reduced[pivot] = reduced[pivot], reduced[first_free]
        row = [x / reduced[first_free][col] for x in reduced[first_free]]
        reduced[first_free] = row
        for r, other in enumerate(reduced):
            if r != first_free and other[col]:
                reduced[r] = [x - other[col] * y for x, y in zip(other, row, strict=True)]
        pivots.append(col)
    raise AssertionError("Expected a column dependence")


def sparse_replay(center, rows):
    point = list(center)
    active = [i for i, value in enumerate(point) if value]
    while len(active) > len(rows):
        direction = null_direction(rows, active[:len(rows) + 1])
        scale = min(point[i] / v for i, v in direction.items() if v > 0)
        for i, v in direction.items():
            point[i] -= scale * v
        active = [i for i in active if point[i]]
    assert min(point) == 0
    assert [dot(row, point) for row in rows] == [dot(row, center) for row in rows]
    return point


def pressure_from_hit(hit, active_drop):
    return 1 - active_drop + active_drop / (1 - hit)


def solve_pressure(point, catalogue, active_drop):
    """Solve the pressure at the inlet from the modified nodal balance."""
    inlet_resistance = 1 / active_drop - 1
    pressures = []
    for mask, weakening in catalogue:
        conductances = [p * (1 - weakening) if i in mask else p
                        for i, p in enumerate(point)]
        g = sum(conductances)
        if inlet_resistance:
            f = 1 / inlet_resistance
            # Nodal matrix rows are (f, -f) and (-f, f+g), with inlet load one.
            pressure = (f + g) / (f * (f + g) - f * f)
        else:
            pressure = 1 / g
        pressures.append(active_drop * pressure)
    return max(pressures)


def interval_screen(point, regions, masses, catalogue, active_drop, margin, cap=None,
                    *, promised=False):
    beta = max(strength for _, strength in catalogue)
    cutoff = margin * (1 - beta) ** 2 / (4 * active_drop * beta)
    band = margin if promised else 0
    leaves = list(zip(regions, masses, strict=True))
    reads = 0
    while True:
        sets = [(frozenset(group), mass) for group, mass in leaves]
        lower_hits, upper_hits = [], []
        for mask, strength in catalogue:
            lower_hits.append(strength * sum(mass for group, mass in sets if group <= mask))
            upper_hits.append(strength * sum(mass for group, mass in sets if group & mask))
        lower = pressure_from_hit(max(lower_hits), active_drop)
        upper = pressure_from_hit(max(upper_hits), active_drop)
        if cap is not None and (upper < cap + band or lower > cap - band):
            return lower, upper, reads
        children = []
        for group, mass in leaves:
            if len(group) == 1 or mass <= cutoff:
                children.append((group, mass))
                continue
            half = len(group) // 2
            left, right = group[:half], group[half:]
            left_mass = sum(point[i] for i in left)
            children.extend(((left, left_mass), (right, mass - left_mass)))
            reads += 1
        if len(children) == len(leaves):
            assert upper - lower <= margin / 2
            return lower, upper, reads
        leaves = children


def records():
    for name, sizes, masses, strengths, budgets, span, active_drop in CASES:
        starts = [0] + [sum(sizes[:i + 1]) for i in range(len(sizes))]
        regions = [tuple(range(lo, hi)) for lo, hi in zip(starts[:-1], starts[1:])]
        region_rows = [[int(i in group) for i in range(sum(sizes))] for group in regions]
        center = [mass / len(group) for group, mass in zip(regions, masses, strict=True)
                  for _ in group]
        catalogue = [
            (frozenset(group[(offset + i) % len(group)] for i in range(span)), strength)
            for group, strength in zip(regions, strengths, strict=True)
            for offset in range(len(group))
        ]
        center_hits = [strength * sum(center[i] for i in mask)
                       for mask, strength in catalogue]
        a0, a_floor = max(center_hits), min(center_hits)
        lo_pressure = solve_pressure(center, catalogue, active_drop)
        assert lo_pressure == pressure_from_hit(a0, active_drop)
        checks = [(k, F(1, 4)) for k in budgets]
        if name == "single":
            checks.append((7, F(1, 2)))
        for budget, weight in checks:
            support = len(regions) + budget
            sparse_hit = min(
                max(beta * mass / count for beta, mass, count
                    in zip(strengths, masses, counts, strict=True))
                for counts in product(*(range(1, min(n, budget + 1) + 1) for n in sizes))
                if sum(counts) <= support
            )
            reject = pressure_from_hit(weight * a_floor + (1 - weight) * sparse_hit, active_drop)
            cap = (lo_pressure + reject) / 2
            margin = (reject - lo_pressure) / 2
            assert margin > 0
            if (name, budget, weight) in (("single", 7, F(1, 2)), ("overlap", 8, F(1, 4))):
                assert margin >= F(1, 100)
            if name == "overlap" and budget == 12:
                trial_lower = 1 / (1 - active_drop * a0)
                trial_upper = 1 + active_drop * a0 / (1 - strengths[0])
                assert lo_pressure < cap and trial_lower <= cap < trial_upper

            def check_screen(point, pressure):
                lower, upper, full = interval_screen(
                    point, regions, masses, catalogue, active_drop, margin)
                early_lower, early_upper, early = interval_screen(
                    point, regions, masses, catalogue, active_drop, margin, cap)
                assert early_lower <= lower <= pressure <= upper <= early_upper
                assert (early_upper < cap) == (pressure < cap)
                assert (early_lower > cap) == (pressure > cap)
                assert early <= full <= sum(sizes) - len(regions)
                return full, early

            center_reads = check_screen(center, lo_pressure)
            for policy in POLICIES:
                rows, replies = observe(center, regions, budget, policy)
                sparse = sparse_replay(center, region_rows + rows)
                witness = [weight * p + (1 - weight) * q
                           for p, q in zip(center, sparse, strict=True)]
                assert min(witness) > 0
                assert [dot(row, witness) for row in region_rows] == list(masses)
                assert observe(witness, regions, budget, policy) == (rows, replies)
                pressure = solve_pressure(witness, catalogue, active_drop)
                assert pressure - cap >= margin and cap - lo_pressure == margin
                reads = check_screen(witness, pressure)
                yield (name, budget, weight, policy, sum(bool(p) for p in sparse),
                       cap, margin, lo_pressure, pressure, *center_reads, *reads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare with the archived table")
    args = parser.parse_args()
    header = ("network", "budget", "mix", "policy", "sparse_support", "cap", "margin",
              "center_pressure", "witness_pressure", "center_full_reads", "center_early_reads",
              "witness_full_reads", "witness_early_reads")
    rows = [header] + [tuple(map(str, row)) for row in records()]
    if args.verify:
        with OUT.open(newline="") as stream:
            assert rows == [tuple(row) for row in csv.reader(stream)]
    else:
        with OUT.open("w", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
    print(f"Checked {len(rows) - 1} exact pressure and transcript certificates.")
