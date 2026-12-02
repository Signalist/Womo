"""Find the largest admissible catalogue-wide weakening on a fixed grid."""

import argparse
import csv
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time

import numpy as np
from scipy.linalg import cho_solve_banded

from heldout_pressure_moments import CAPS, GAMMA, GUARD, Catalogue
from heldout_pressure_moments import moments_interval, two_moment_interval
from pair_transfer import Independent
from pressure_summary import asset_records


HERE = Path(__file__).resolve().parent
GRID_LAST = 48
GRID_SCALE = 64
METHODS = ("cached", "anchored", "moments", "moments_anchored")
TIMINGS = HERE / "strength-design.csv"
BOUNDARIES = HERE / "strength-design-boundaries.csv"


def scalar_anchor(alpha, value, beta):
    ratio = beta / alpha
    atom = value / (ratio + (1 - ratio) * value)
    chord = 1 + (value - 1) * ratio * (1 - alpha) / (1 - beta)
    return (chord, atom) if beta <= alpha else (atom, chord)


def energy_anchor(alpha, value, derivative, beta):
    delta = beta - alpha
    lower = value / (1 - delta * derivative / value)
    upper = value + delta * derivative * (1 - alpha) / (1 - beta)
    return lower, upper


def scalar_controls():
    rng = np.random.default_rng(589211)
    spectra = [(np.array([0.]), np.array([1.])), (np.array([1.]), np.array([1.])),
               (np.array([0., 1.]), np.array([.3, .7]))]
    spectra += [(rng.uniform(size=9), rng.dirichlet(np.ones(9))) for _ in range(80)]
    for support, mass in spectra:
        for alpha in (.125, .375, .625):
            anchor = mass @ (1 / (1 - alpha * support))
            slope = mass @ (support / (1 - alpha * support)**2)
            for beta in (0., .125, .25, .5, .625, .75):
                true = mass @ (1 / (1 - beta * support))
                for low, high in (scalar_anchor(alpha, anchor, beta),
                                  energy_anchor(alpha, anchor, slope, beta)):
                    assert low - GUARD <= true <= high + GUARD
                if beta:
                    first, second, third = [mass @ (beta * support)**j for j in (1, 2, 3)]
                    for low, high in (two_moment_interval(first, second, beta),
                                      moments_interval(first, second, third, beta)):
                        assert low - GUARD <= true <= high + GUARD


class Search:
    def __init__(self, catalogue, material, method):
        self.catalogue = catalogue
        self.material = material
        self.use_moments = method.startswith("moments")
        self.use_anchor = method.endswith("anchored")
        self.factor, self.nominal_field, self.hits = catalogue.prepare(material)
        self.nominal = self.nominal_field[0]
        self.order = np.argsort(-self.hits, kind="stable")
        self.pressures = {}
        self.second = {}
        self.third = {}
        self.exact = self.rhs = self.products = self.energies = self.queries = 0

    def cached_bounds(self, member, beta, lower, upper):
        samples = self.pressures.get(member)
        if samples is None:
            return lower, upper
        for alpha, value, slope in samples:
            if alpha == beta:
                return value, value
            if alpha < beta:
                lower = max(lower, value - GUARD)
            else:
                upper = min(upper, value + GUARD)
            low, high = scalar_anchor(alpha, value, beta)
            lower, upper = max(lower, low - GUARD), min(upper, high + GUARD)
            if self.use_anchor:
                low, high = energy_anchor(alpha, value, slope, beta)
                lower, upper = max(lower, low - GUARD), min(upper, high + GUARD)
        for (a, p, _), (b, q, _) in pairwise([(0., 1., None), *samples]):
            secant = p + (q - p) * (beta - a) / (b - a)
            if a <= beta <= b:
                upper = min(upper, secant + GUARD)
            else:
                lower = max(lower, secant - GUARD)
        return lower, upper

    def second_moment(self, member):
        catalogue = self.catalogue
        if member not in self.second:
            residual = catalogue.apply_update(member, self.nominal_field, self.material)
            image = cho_solve_banded((self.factor, True), residual, check_finite=False)
            self.second[member] = float(residual @ image / self.nominal), image
            self.rhs += 1
        return self.second[member]

    def third_moment(self, member, image):
        if member not in self.third:
            update = self.catalogue.apply_update(member, image, self.material)
            self.third[member] = float(image @ update / self.nominal)
            self.products += 1
        return self.third[member]

    def moment_bounds(self, member, beta, cap, lower, upper):
        second, image = self.second_moment(member)
        ratio = beta / GAMMA
        first = beta * self.hits[member]
        low, high = two_moment_interval(first, ratio**2 * second, beta)
        lower, upper = max(lower, low - GUARD), min(upper, high + GUARD)
        if lower <= cap < upper:
            third = ratio**3 * self.third_moment(member, image)
            low, high = moments_interval(first, ratio**2 * second, third, beta)
            lower, upper = max(lower, low - GUARD), min(upper, high + GUARD)
        return lower, upper

    def solve(self, member, beta):
        catalogue = self.catalogue
        field = catalogue.flow.potential(self.material * (1 - beta * (catalogue.mask[member] < 1)))
        pressure = float(field[0] / self.nominal)
        derivative = None
        if self.use_anchor:
            values = np.append(field, 0.)[catalogue.dofs[member]]
            local_energy = np.sum((values @ catalogue.local) * values, axis=1)
            derivative = float(self.material.ravel()[catalogue.affected[member]] @ local_energy
                               / self.nominal)
            self.energies += 1
        samples = self.pressures.setdefault(member, [])
        samples.append((beta, pressure, derivative))
        samples.sort(key=lambda row: row[0])
        self.exact += 1
        return pressure

    def passes(self, beta, cap):
        self.queries += 1
        hits = self.hits
        if 1 / (1 - beta * hits[self.order[0]]) - GUARD > cap:
            return False
        for member in self.order:
            upper = 1 + (beta / (1 - beta)) * hits[member] + GUARD
            if upper <= cap:
                break
            lower = 1 / (1 - beta * hits[member]) - GUARD
            lower, upper = self.cached_bounds(member, beta, lower, upper)
            if self.use_moments and lower <= cap < upper:
                lower, upper = self.moment_bounds(member, beta, cap, lower, upper)
            assert lower <= upper + GUARD
            if lower > cap or (upper > cap and self.solve(member, beta) > cap):
                return False
        return True

    def design(self, cap):
        accepted, rejected = 0, GRID_LAST + 1
        while rejected - accepted > 1:
            middle = (accepted + rejected) // 2
            if self.passes(middle / GRID_SCALE, cap):
                accepted = middle
            else:
                rejected = middle
        return accepted


def physical_boundary(index, material, catalogue, independent, nominal, cache, scale=GRID_SCALE):
    if index not in cache:
        beta = index / scale
        head, flow = [], []
        for mask in catalogue.mask:
            changed = material * (1 - beta * (mask < 1))
            head.append(independent.pressure(changed) / nominal[0])
            flow.append(catalogue.flow.pressure(changed) / nominal[1])
        np.testing.assert_allclose(head, flow, rtol=0, atol=GUARD)
        cache[index] = (float(max(head)), float(max(flow)))
    return cache[index]


def archive(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return row["sha256"], float(row["cap"]), row["method"], int(row["repeat"])


def run(verify=False):
    scalar_controls()
    catalogue, independent = Catalogue(32), Independent(32)
    if verify:
        with TIMINGS.open(newline="") as stream:
            previous = {key(r): r for r in csv.DictReader(stream) if int(r["repeat"]) == 0}
        with BOUNDARIES.open(newline="") as stream:
            old_boundaries = list(csv.DictReader(stream))
    else:
        previous, old_boundaries = {}, []
    rows, boundaries = [], []
    start = process_time()
    for position, (site, digest, material, _) in enumerate(asset_records()):
        truth = {}
        nominal = independent.pressure(material), catalogue.flow.pressure(material)
        assert abs(nominal[0] - nominal[1]) <= GUARD
        for cap_index, cap in enumerate(CAPS[:3]):
            designs = set()
            for repeat in range(1 if verify else 3):
                shift = (position + cap_index + repeat) % len(METHODS)
                for method in METHODS[shift:] + METHODS[:shift]:
                    now = perf_counter_ns()
                    search = Search(catalogue, material, method)
                    index = search.design(cap)
                    elapsed = perf_counter_ns() - now
                    designs.add(index)
                    row = dict(source=site, sha256=digest, cap=cap, repeat=repeat, method=method,
                               grid_index=index, queries=search.queries, exact=search.exact,
                               rhs=search.rhs, products=search.products, energies=search.energies,
                               elapsed_ns=elapsed)
                    if verify:
                        old = previous.pop(key(row))
                        assert all(str(value) == old[column] for column, value in row.items()
                                   if column != "elapsed_ns")
                    rows.append(row)
            assert len(designs) == 1, (site, digest, cap, designs)
            index, = designs
            accepted = physical_boundary(index, material, catalogue, independent, nominal, truth)
            rejected = (physical_boundary(index + 1, material, catalogue, independent, nominal, truth)
                        if index < GRID_LAST else ("", ""))
            assert max(accepted) <= cap
            assert index == GRID_LAST or min(rejected) > cap
            pressures = ["" if p == "" else f"{p:.12f}" for p in (*accepted, *rejected)]
            boundaries.append(dict(source=site, sha256=digest, cap=cap, grid_index=index,
                                   pass_head=pressures[0], pass_flow=pressures[1],
                                   next_head=pressures[2], next_flow=pressures[3]))
        assert process_time() - start < 240
    assert len(boundaries) == 95 * 3 and not previous
    if verify:
        assert [{k: str(v) for k, v in row.items()} for row in boundaries] == old_boundaries
    else:
        archive(TIMINGS, rows)
        archive(BOUNDARIES, boundaries)
        totals = defaultdict(list)
        for row in rows:
            totals[row["method"], row["sha256"], row["cap"]].append(row)
        for method in METHODS:
            panel = [items for (arm, _, _), items in totals.items() if arm == method]
            print(method, f'{sum(median(i["elapsed_ns"] for i in g) for g in panel)/1e9:.6f}',
                  {key: sum(g[0][key] for g in panel)
                   for key in ("exact", "rhs", "products", "energies")})
    print(f"Verified {len(rows)} design runs in {process_time()-start:.2f} CPU seconds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.verify)
