"""Invert moment pressure bounds at a fixed cap to certify grid strength."""

import argparse
import csv
from collections import defaultdict
from math import floor, sqrt
from statistics import median
from time import perf_counter_ns, process_time

import numpy as np

from strength_design import BOUNDARIES as PRIOR
from strength_design import CAPS, GAMMA, GRID_SCALE, GUARD, HERE, Catalogue, Independent
from strength_design import Search, archive, asset_records, physical_boundary
from strength_design import moments_interval, two_moment_interval


METHODS = ("bisect", "bracket_bisect", "inverse", "midpoint_inverse")
OUT = HERE / "strength-frontier.csv"
TRUTH = HERE / "strength-frontier-boundaries.csv"
FINE_SCALE = 1024
ROOT_GUARD = 1e-10
MOMENT_FLOOR = 1e-13


def nominal_bracket(hits, cap, scale):
    low_excess, high_excess = cap - GUARD - 1, cap + GUARD - 1
    largest_index = 3 * scale // 4
    safe = low_excess / (low_excess + hits)
    possible = high_excess / ((cap + GUARD) * np.maximum(hits, MOMENT_FLOOR))
    lower = np.clip(np.floor((safe - ROOT_GUARD) * scale), 0, largest_index).astype(int)
    upper = np.clip(np.floor((possible + ROOT_GUARD) * scale), 0, largest_index).astype(int)
    return lower, upper


def first_root(excess, linear, quadratic):
    discriminant = linear * linear - 4 * excess * quadratic
    if linear <= 0 or discriminant < 0:
        return None
    return 2 * excess / (linear + sqrt(discriminant))


def two_atom_root(cap, mean, total, product):
    excess = cap - 1
    return first_root(excess, excess * total + mean, cap * product)


def cutoffs(cap, first, second, third=None):
    """Roots of the upper and lower pressure bounds, respectively."""
    lower_target, upper_target = cap - GUARD, cap + GUARD
    if third is None:
        if not 0 < first < 1 or not first * first <= second <= first:
            return None, None
        inner = (first - second) / (1 - first)
        safe = two_atom_root(lower_target, first, 1 + inner, inner)
        possible = two_atom_root(upper_target, first, second / first, 0)
        return safe, possible

    safe = possible = None
    variance, gap = second - first * first, first - second
    if gap > MOMENT_FLOOR:
        node = (second - third) / gap
        if 0 < node < 1:
            weight = gap / (node * (1 - node))
            top_weight = first - node * weight
            if top_weight >= 0 and 1 - weight - top_weight >= 0:
                excess = lower_target - 1
                safe = first_root(excess, excess * (1 + node) + first,
                                  excess * node + first * (1 + node) - second)
    if variance > MOMENT_FLOOR:
        total = (third - first * second) / variance
        product = (first * third - second * second) / variance
        spread = total * total - 4 * product
        if spread >= 0:
            left, right = (total - sqrt(spread)) / 2, (total + sqrt(spread)) / 2
            if 0 <= left <= first <= right <= 1:
                possible = two_atom_root(upper_target, first, total, product)
    return safe, possible


def controls():
    rng = np.random.default_rng(917014)
    for _ in range(800):
        spectrum = rng.uniform(0, 1, 8)
        weight = rng.dirichlet(np.ones(8))
        first, second, third = (weight @ spectrum**j for j in (1, 2, 3))
        cap = rng.uniform(1.01, 1.8)
        for order in (None, third):
            safe, possible = cutoffs(cap, first, second, order)
            assert safe is not None and possible is not None
            if safe <= .75:
                assert weight @ (1 / (1 - safe * spectrum)) <= cap
                safe_moments = (safe * first, safe**2 * second)
                safe_pressure = (two_moment_interval(*safe_moments, safe) if order is None
                                 else moments_interval(*safe_moments, safe**3 * order, safe))
                assert abs(safe_pressure[1] - (cap - GUARD)) < 1e-9
            if possible <= .75:
                assert weight @ (1 / (1 - possible * spectrum)) >= cap
                possible_moments = (possible * first, possible**2 * second)
                possible_pressure = (two_moment_interval(*possible_moments, possible) if order is None
                                     else moments_interval(*possible_moments, possible**3 * order,
                                                           possible))
                assert abs(possible_pressure[0] - (cap + GUARD)) < 1e-9


def bisection(search, cap, scale, bracketed):
    lower, upper = 0, 3 * scale // 4
    if bracketed:
        hit = float(search.hits[search.order[0]])
        excess = cap - GUARD - 1
        safe = excess / (excess + hit)
        possible = (cap + GUARD - 1) / ((cap + GUARD) * max(hit, MOMENT_FLOOR))
        lower = max(0, min(upper, floor((safe - ROOT_GUARD) * scale)))
        upper = max(0, min(upper, floor((possible + ROOT_GUARD) * scale)))
    upper += 1
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if search.passes(middle / scale, cap):
            lower = middle
        else:
            upper = middle
    return lower, 0


def refine_member(search, member, cap, scale, trial, stage, lo, hi, infer_from_cache):
    if stage < 2:
        second, image = search.second_moment(member)
        third = search.third_moment(member, image) / GAMMA**3 if stage == 1 else None
        a, b = cutoffs(cap, search.hits[member], second / GAMMA**2, third)
        new_lo = lo if a is None else max(lo, floor((a - ROOT_GUARD) * scale))
        new_hi = hi if b is None else min(hi, floor((b + ROOT_GUARD) * scale))
        return (new_lo, new_hi) if new_lo <= new_hi else (lo, hi)
    beta = trial / scale
    if infer_from_cache:
        p_lower, p_upper = search.cached_bounds(member, beta, 1 - GUARD, float("inf"))
        if p_lower > cap:
            return lo, trial - 1
        if p_upper <= cap:
            return trial, hi
    if search.solve(member, beta) <= cap:
        return trial, hi
    return lo, trial - 1


def invert(search, cap, scale, midpoint):
    lower, upper = nominal_bracket(search.hits, cap, scale)
    stages = np.zeros(len(lower), dtype=np.int8)
    updates = 0
    while True:
        member = int(np.argmin(lower))
        accepted, possible = int(lower[member]), int(upper.min())
        if accepted == possible:
            return accepted, updates
        assert accepted < possible
        trial = (accepted + possible + 1) // 2
        if midpoint:
            search.queries += 1
        for member in search.order if midpoint else (member,):
            while lower[member] < trial <= upper[member]:
                stage = stages[member]
                lower[member], upper[member] = refine_member(
                    search, member, cap, scale, trial, stage, lower[member], upper[member], midpoint)
                stages[member] = min(2, stage + 1)
                updates += 1
                if not midpoint:
                    break
            if trial > upper[member]:
                break


def benchmark(catalogue, material, cap, scale, method):
    start = perf_counter_ns()
    search = Search(catalogue, material, "moments")
    if method.endswith("inverse"):
        result, updates = invert(search, cap, scale, method == "midpoint_inverse")
    else:
        result, updates = bisection(search, cap, scale, method == "bracket_bisect")
    return dict(grid_index=result, queries=search.queries, updates=updates, exact=search.exact,
                rhs=search.rhs, products=search.products, elapsed_ns=perf_counter_ns() - start)


def panel_meshes(site, number):
    refine = (number % 6 == 0 if site == "Bolstern" else number in (0, 5, 10)
              if site == "Pleasant Lake" else number < 4)
    return (32, 64) if refine else (32,)


def row_key(row):
    return tuple(str(row[k]) for k in ("size", "scale", "sha256", "cap", "method", "repeat"))


def summarize(rows):
    cases = defaultdict(list)
    for row in rows:
        cases[row_key(row)[:-1]].append(row)
    for size, scale in ((32, GRID_SCALE), (64, GRID_SCALE), (64, FINE_SCALE)):
        for method in METHODS:
            subset = [samples for (n, s, _, _, mode), samples in cases.items()
                      if (int(n), int(s), mode) == (size, scale, method)]
            seconds = sum(median(r["elapsed_ns"] for r in group) for group in subset) / 1e9
            print(size, scale, method, len(subset), f"{seconds:.6f}",
                  {field: sum(g[0][field] for g in subset)
                   for field in ("queries", "updates", "rhs", "products", "exact")})


def run(verify, retime):
    controls()
    with PRIOR.open(newline="") as stream:
        prior = {(r["sha256"], float(r["cap"])): int(r["grid_index"])
                 for r in csv.DictReader(stream)}
    saved, truth_archive = {}, []
    if verify:
        with OUT.open(newline="") as stream:
            saved = {row_key(r): r for r in csv.DictReader(stream) if r["repeat"] == "0"}
    if verify or retime:
        with TRUTH.open(newline="") as stream:
            truth_archive = list(csv.DictReader(stream))
    lookup = {(int(r["scale"]), r["sha256"], float(r["cap"])): r for r in truth_archive}
    rows, truths = [], []
    models = {size: Catalogue(size) for size in (32, 64)}
    reference = Independent(64)
    counts = defaultdict(int)
    start = process_time()
    for position, (site, digest, base, _) in enumerate(asset_records()):
        index = counts[site]
        counts[site] += 1
        for size in panel_meshes(site, index):
            catalogue = models[size]
            material = base if size == 32 else base.repeat(2, axis=0).repeat(2, axis=1)
            cached_truth = {}
            if size == 64 and not retime:
                nominal = reference.pressure(material), catalogue.flow.pressure(material)
                assert abs(nominal[0] - nominal[1]) < GUARD
            for scale in (GRID_SCALE,) if size == 32 else (GRID_SCALE, FINE_SCALE):
                for c, cap in enumerate(CAPS[:3]):
                    designs = set()
                    for repeat in range(1 if verify else 3):
                        shift = (position + c + repeat) % len(METHODS)
                        for method in METHODS[shift:] + METHODS[:shift]:
                            result = benchmark(catalogue, material, cap, scale, method)
                            designs.add(result["grid_index"])
                            row = dict(size=size, scale=scale, source=site, sha256=digest, cap=cap,
                                       method=method, repeat=repeat, **result)
                            if verify:
                                old = saved.pop(row_key(row))
                                assert all(str(v) == old[k] for k, v in row.items() if k != "elapsed_ns")
                            rows.append(row)
                    assert len(designs) == 1, (digest, size, scale, cap, designs)
                    bound, = designs
                    if size == 32:
                        assert bound == prior[digest, cap]
                        continue
                    is_full = bound == 3 * scale // 4
                    if retime:
                        truth = lookup[scale, digest, cap]
                        assert bound == int(truth["grid_index"])
                        assert max(float(truth[k]) for k in ("pass_head", "pass_flow")) <= cap
                        assert is_full or min(float(truth[k]) for k in ("next_head", "next_flow")) > cap
                        truths.append(truth)
                        continue
                    scale_factor = FINE_SCALE // scale
                    accepted = physical_boundary(bound * scale_factor, material, catalogue,
                                                 reference, nominal, cached_truth, FINE_SCALE)
                    rejected = (("", "") if is_full else
                                physical_boundary((bound + 1) * scale_factor, material, catalogue,
                                                  reference, nominal, cached_truth, FINE_SCALE))
                    assert max(accepted) <= cap and (is_full or min(rejected) > cap)
                    pressures = ["" if p == "" else f"{p:.12f}" for p in (*accepted, *rejected)]
                    truths.append(dict(size=size, scale=scale, source=site, sha256=digest,
                                       cap=cap, grid_index=bound, pass_head=pressures[0],
                                       pass_flow=pressures[1], next_head=pressures[2],
                                       next_flow=pressures[3]))
        assert process_time() - start < 360
    assert sum(counts.values()) == 95 and len(truths) == 19 * 2 * 3 and not saved
    if verify or retime:
        assert [{k: str(v) for k, v in r.items()} for r in truths] == truth_archive
    if not verify:
        archive(OUT, rows)
        if not retime:
            archive(TRUTH, truths)
        summarize(rows)
    print(f"Verified {len(rows)} runs and {len(truths)} refined boundaries in {process_time()-start:.2f} CPU seconds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Recompute all independent boundaries")
    mode.add_argument("--retime", action="store_true", help="Use saved independent boundaries")
    args = parser.parse_args()
    run(args.verify, args.retime)
