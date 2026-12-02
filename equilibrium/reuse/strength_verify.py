"""Independently verify pressure-capped designs in the fixed-head assembly."""

import argparse
import csv
from hashlib import sha256
from statistics import median
from time import perf_counter_ns, process_time

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, solveh_banded
from scipy.linalg.blas import dsbmv

from spe10 import reservoir
from fixed_geometry import darcy
from strength_design import Catalogue, Independent, Search, archive
from strength_frontier import GAMMA, GUARD, HERE, bisection
from strength_transfer import CAPS, LAST, SCALE, pressures, read_windows


METHODS = ("direct", "nominal", "pcg", "replay")
STRIPS = ((75, 0), (115, 42))
AUDIT_LAYERS = (1, 18, 35, 36, 60, 85)
TIMINGS = HERE / "strength-verify-timing.csv"
TRUTH = HERE / "strength-verify-boundaries.csv"


class HeadAssembly:
    """Reuse unit-conductivity quadrature and independently fix the boundary heads."""

    def __init__(self, catalogue):
        self.reference = Independent(32)
        reference = self.reference
        self.mask = catalogue.mask < 1
        self.flat_masks = self.mask.reshape(len(self.mask), -1)
        self.basis_data = darcy.diffusion.coo_data(
            reference.basis, k=np.ones((len(reference.cell), 1)))
        rows, cols = self.basis_data.indices
        self.cells = np.tile(reference.cell, len(rows) // len(reference.cell))
        self.free = reference.free
        # Match the fixed-flow witness to the coordinates of this independent mesh.
        x, y = np.rint(32 * reference.basis.mesh.p).astype(int)
        self.witness_nodes = catalogue.flow.nodes[y, x]
        self.size = int(self.free.sum())
        node_to_free = np.cumsum(self.free) - 1
        row, col = node_to_free[rows], node_to_free[cols]
        interior = self.free[rows] & self.free[cols] & (row >= col)
        rhs = self.free[rows] & reference.left[cols]
        left = reference.left[rows] & reference.left[cols]
        keep = interior | rhs | left
        rows_kept = np.flatnonzero(keep)
        band = (row[interior] - col[interior]) * self.size + col[interior]
        self.width = int(band.max() // self.size)
        self.band_length = (self.width + 1) * self.size
        keys = np.full(len(rows), self.band_length + self.size, dtype=int)
        keys[interior] = band
        keys[rhs] = self.band_length + row[rhs]
        self.indices = keys[rows_kept]
        self.kept = rows_kept
        self.kept_cells = self.cells[rows_kept]
        self.multiplier = np.where(rhs[keep], -1., 1.)

    def matrix(self, weights, beta=0., member=None):
        contributions = self.multiplier * weights[self.kept]
        if member is not None:
            contributions *= 1 - beta * self.flat_masks[member, self.kept_cells]
        result = np.bincount(self.indices, weights=contributions,
                             minlength=self.band_length + self.size + 1)
        return (result[:self.band_length].reshape(-1, self.size),
                result[self.band_length:-1], result[-1])

    def multiply(self, band, vector):
        return dsbmv(self.width, 1., band, vector, lower=1)

    def energy_shares(self, nominal, weights, conductance):
        p = self.reference.left.astype(float)
        p[self.free] = nominal
        rows, cols = self.basis_data.indices
        work = np.bincount(self.cells, weights=weights * p[rows] * p[cols],
                           minlength=self.mask.shape[1] * self.mask.shape[2])
        assert abs(work.sum() / conductance - 1) < GUARD
        return self.flat_masks @ work / conductance

    def witness(self, search, member):
        cached = search.second.get(member)
        if cached is None:
            return None
        _, image = cached
        nodes = self.witness_nodes[self.free]
        nominal_head = np.append(search.nominal_field, 0.)[nodes] / search.nominal
        return (np.append(image, 0.)[nodes] - nominal_head * image[0]) / (GAMMA * search.nominal)


def conductance(band, rhs, constant):
    x = solveh_banded(band, rhs, lower=True, check_finite=False)
    conductance = constant - rhs @ x
    assert conductance > 0
    return conductance


def evaluate(head, material, search, index, cap, method):
    """Return a threshold verdict, exact fallbacks and independent factor RHSs."""
    start = perf_counter_ns()
    beta = index / SCALE
    weights = head.basis_data.data * material.ravel()[head.cells]
    base, initial_rhs, initial_constant = head.matrix(weights)
    factor = cholesky_banded(base, lower=True, check_finite=False)
    nominal = cho_solve_banded((factor, True), initial_rhs, check_finite=False)
    nominal_conductance = initial_constant - initial_rhs @ nominal
    assert nominal_conductance > 0
    hits = head.energy_shares(nominal, weights, nominal_conductance)
    exact = rhs_count = replay_count = 0
    for member in np.argsort(-hits, kind="stable"):
        if method != "direct":
            if 1 / (1 - beta * hits[member]) - GUARD > cap:
                return False, exact, rhs_count, replay_count, perf_counter_ns() - start
            if 1 + beta * hits[member] / (1 - beta) + GUARD <= cap:
                break
        band, rhs, constant = head.matrix(weights, beta, member)
        if method in ("pcg", "replay"):
            residual = rhs - head.multiply(band, nominal)
            direction = head.witness(search, member) if method == "replay" else None
            if direction is None:
                direction = cho_solve_banded((factor, True), residual, check_finite=False)
                rhs_count += 1
            else:
                replay_count += 1
            image = head.multiply(band, direction)
            norm = direction @ image
            trial = nominal if norm <= 0. else nominal + (direction @ residual / norm) * direction
            action = head.multiply(band, trial)
            residual = rhs - action
            energy = constant + trial @ (action - 2 * rhs)
            error = max(0., float(residual @ cho_solve_banded(
                (factor, True), residual, check_finite=False)))
            rhs_count += 1
            low, high = energy - error / (1 - beta), energy - error
            if high > 0 and nominal_conductance / high - GUARD > cap:
                return False, exact, rhs_count, replay_count, perf_counter_ns() - start
            if low > 0 and nominal_conductance / low + GUARD <= cap:
                continue
        exact += 1
        if nominal_conductance / conductance(band, rhs, constant) > cap:
            return False, exact, rhs_count, replay_count, perf_counter_ns() - start
    return True, exact, rhs_count, replay_count, perf_counter_ns() - start


def check_direction(head, material, search):
    weights = head.basis_data.data * material.ravel()[head.cells]
    base, rhs, _ = head.matrix(weights)
    factor = cholesky_banded(base, lower=True, check_finite=False)
    nominal = cho_solve_banded((factor, True), rhs, check_finite=False)
    for member in search.second:
        band, trial_rhs, _ = head.matrix(weights, GAMMA, member)
        residual = trial_rhs - head.multiply(band, nominal)
        independent = cho_solve_banded((factor, True), residual, check_finite=False)
        np.testing.assert_allclose(GAMMA * head.witness(search, member), independent,
                                   rtol=1e-7, atol=1e-9)


def holdout_windows():
    raw = reservoir()
    for strip, (y, x) in enumerate(STRIPS, start=1):
        for layer in range(1, 86):
            tile, vertical = raw[:2, layer - 1, y:y + 32, x:x + 16]
            assert np.array_equal(tile, vertical) and np.all(np.isfinite(tile) & (tile > 0))
            digest = sha256(tile.astype("<f8").tobytes()).hexdigest()
            material = np.repeat(tile, 2, axis=1) / np.sqrt(tile.min() * tile.max())
            yield str(strip), layer, digest, material


def independent_audit(head, catalogue, material, index, audit):
    nom_flow = catalogue.flow.pressure(material)
    expected = pressures(catalogue, material, index, catalogue.flow.pressure, nom_flow)
    weights = head.basis_data.data * material.ravel()[head.cells]
    nom_head = conductance(*head.matrix(weights))
    independent = np.array([nom_head / conductance(*head.matrix(weights, index / SCALE, member))
                            for member in range(len(head.mask))])
    np.testing.assert_allclose(independent, expected, rtol=0, atol=GUARD)
    if audit:
        ref = head.reference
        slow = pressures(catalogue, material, index, ref.pressure, ref.pressure(material))
        np.testing.assert_allclose(independent, slow, rtol=0, atol=GUARD)
    return independent.max(), expected.max()


def confirm(path, rows, ignored=(), repeat=False):
    with path.open(newline="") as stream:
        saved = [r for r in csv.DictReader(stream) if not repeat or r["repeat"] == "0"]
    assert len(saved) == len(rows), path
    for old, new in zip(saved, rows, strict=True):
        assert all(old[k] == str(v) for k, v in new.items() if k not in ignored), (old, new)


def run(development, verify):
    start = process_time()
    catalogue = Catalogue(32)
    head = HeadAssembly(catalogue)
    data = read_windows(True) if development else holdout_windows()
    timings, boundaries = [], []
    repeats = 1 if verify or development else 5
    for strip, layer, digest, material in data:
        for cap_no, cap in enumerate(CAPS):
            for repeat in range(repeats):
                now = perf_counter_ns()
                search = Search(catalogue, material, "moments")
                index, _ = bisection(search, cap, SCALE, True)
                search_ns = perf_counter_ns() - now
                if repeat == 0:
                    check_direction(head, material, search)
                offset = (layer + cap_no + repeat) % len(METHODS)
                assert 0 <= index < LAST
                for step, expected in ((0, True), (1, False)):
                    if repeat == 0:
                        expensive = layer in ((1, 36) if development else AUDIT_LAYERS)
                        head_max, flow_max = independent_audit(
                            head, catalogue, material, index + step, expensive)
                        assert (head_max <= cap) == (flow_max <= cap) == expected
                        boundaries.append(dict(strip=strip, layer=layer, sha256=digest, cap=cap,
                                               step=step, grid_index=index + step,
                                               head=f"{head_max:.11f}", flow=f"{flow_max:.11f}"))
                    for method in METHODS[offset:] + METHODS[:offset]:
                        verdict, exact, rhs, reused, verification_ns = evaluate(
                            head, material, search, index + step, cap, method)
                        assert verdict == expected, (strip, layer, cap, step, method)
                        timings.append(dict(strip=strip, layer=layer, sha256=digest, cap=cap,
                                            step=step, repeat=repeat, method=method, exact=exact,
                                            nominal_rhs=rhs, replayed=reused, search_ns=search_ns,
                                            verification_ns=verification_ns))
        if process_time() - start > (60 if development else 240):
            raise RuntimeError(f"CPU limit after strip {strip} layer {layer}")
        if not development and layer % 20 == 0:
            print(f"Strip {strip}, layer {layer}, {process_time() - start:.1f} CPU seconds",
                  flush=True)
    assert len(boundaries) == (64 if development else 680)
    if verify:
        confirm(TRUTH, boundaries)
        confirm(TIMINGS, timings, ("search_ns", "verification_ns"), repeat=True)
    elif not development:
        archive(TRUTH, boundaries)
        archive(TIMINGS, timings)
    summarize(timings, development)
    print(f"Checked {len(boundaries)} pressure labels and executed {len(timings)} verifier "
          f"runs in {process_time() - start:.2f} CPU seconds.", flush=True)


def summarize(rows, development=False):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("step", "layer", "strip", "cap", "method"))
        groups.setdefault(key, []).append(r)
    verified = np.zeros((85, len(METHODS)))
    for step in (0, 1):
        for method in METHODS:
            method_groups = [(key, group) for key, group in groups.items()
                             if int(key[0]) == step and key[-1] == method]
            counters = [sum(int(g[0][k]) for _, g in method_groups)
                        for k in ("exact", "nominal_rhs", "replayed")]
            verification_ns = sum(median(int(r["verification_ns"]) for r in g)
                                  for _, g in method_groups)
            total_ns = 0.
            for key, group in method_groups:
                elapsed = median(int(r["search_ns"]) + int(r["verification_ns"]) for r in group)
                total_ns += elapsed
                if step == 0:
                    verified[int(key[1]) - 1, METHODS.index(method)] += elapsed
            print(step, method, counters, f"{verification_ns / 1e9:.6f} s verify",
                  f"{total_ns / 1e9:.6f} s search+verify")
    if not development:
        rng = np.random.default_rng(916341)
        blocks = verified.reshape(17, 5, len(METHODS)).sum(axis=1)
        draws = (blocks[rng.integers(0, 7, size=(10_000, 7))].sum(axis=1)
                 + blocks[rng.integers(7, 17, size=(10_000, 10))].sum(axis=1))
        interval = np.quantile(1 - draws[:, -1] / draws[:, :-1].min(axis=1), [.05, .95])
        summed = verified.sum(axis=0)
        print(f"Replay end-to-end reduction vs fastest control "
              f"{1 - summed[-1] / summed[:-1].min():.3%} "
              f"(90% block interval [{interval[0]:.3%}, {interval[1]:.3%}])")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        with TIMINGS.open(newline="") as stream:
            summarize(list(csv.DictReader(stream)))
    else:
        run(args.development, args.verify)
