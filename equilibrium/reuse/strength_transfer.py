"""Check an energy-anchor strength search on sealed SPE10 spatial strips."""

import argparse
import csv
from hashlib import sha256
import json
from math import floor
from statistics import median
from time import perf_counter_ns, process_time

import numpy as np
from scipy.linalg import cho_solve_banded

from spe10 import reservoir
from strength_design import Catalogue, Independent, Search, archive
from strength_frontier import FINE_SCALE as SCALE
from strength_frontier import GAMMA, GUARD, HERE, ROOT_GUARD, bisection, invert, nominal_bracket


METHODS = ("anchor", "direct", "cg", "moment_bisect", "moment_inverse")
CAPS = (1.05370, 1.09969)
LAST = 3 * SCALE // 4
DEVELOPMENT = (1, 5, 9, 13, 17, 21, 25, 29, 36, 42, 48, 54, 60, 66, 72, 78)
STRIPS = {"development": (10, 4), "holdout_a": (45, 40), "holdout_b": (128, 2)}
TRUTH = HERE / "strength-transfer-boundaries.csv"
TIMINGS = HERE / "strength-transfer-timing.csv"
PROGRESS = HERE.parents[1] / ".tmp/strength-transfer-progress.jsonl"
HOLDOUT_CPU_SECONDS = 330


class AnchoredSearch(Search):
    """Record safe and possible strength endpoints for each footprint."""

    def __init__(self, catalogue, material, cap):
        super().__init__(catalogue, material, "anchored")
        self.lower, self.upper = nominal_bracket(self.hits, cap, SCALE)

    def passes(self, beta, cap):
        self.queries += 1
        index = round(beta * SCALE)
        if index > self.upper.min():
            return False
        for member in self.order:
            if index <= self.lower[member]:
                continue
            value = self.solve(member, beta)
            slope = next(slope for strength, _, slope in self.pressures[member] if strength == beta)
            self.tighten(member, index, value, slope, cap)
            if value > cap:
                return False
        return True

    def tighten(self, member, index, value, slope, cap):
        beta = index / SCALE
        safe_excess = cap - GUARD - value
        scaled_slope = slope * (1 - beta)
        # The upper envelope has a usable root only when it passes at zero.
        if scaled_slope > 0 and value - beta * scaled_slope <= cap - GUARD:
            root = (safe_excess + beta * scaled_slope) / (safe_excess + scaled_slope)
            self.lower[member] = max(self.lower[member], floor((root - ROOT_GUARD) * SCALE))
        if slope > 0:
            root = beta + (1 - value / (cap + GUARD)) * value / slope
            self.upper[member] = min(self.upper[member], floor((root + ROOT_GUARD) * SCALE))
        if value <= cap:
            self.lower[member] = max(self.lower[member], index)
        else:
            self.upper[member] = min(self.upper[member], index - 1)
        assert self.lower[member] <= self.upper[member]


class CGSearch(Search):
    """Reuse the nominal-preconditioned first direction across strengths."""

    def __init__(self, catalogue, material):
        super().__init__(catalogue, material, "cached")
        self.directions = {}

    def cg_interval(self, member, beta, lower, upper):
        catalogue = self.catalogue
        if member not in self.directions:
            r = catalogue.apply_update(member, self.nominal_field, self.material)
            z = cho_solve_banded((self.factor, True), r, check_finite=False)
            bz = catalogue.apply_update(member, z, self.material)
            self.directions[member] = (r, bz, r @ z / self.nominal, z @ bz / self.nominal)
            self.rhs += 1
            self.products += 1
        r, bz, second, third = self.directions[member]
        ratio = beta / GAMMA
        if second <= 1e-15:
            return lower, upper
        step = second / (second - ratio * third)
        residual = ratio * ((1 - step) * r + step * ratio * bz)
        image = cho_solve_banded((self.factor, True), residual, check_finite=False)
        self.rhs += 1
        tail = max(0., residual @ image / self.nominal)
        center = 1 + beta * self.hits[member] + step * ratio**2 * second
        return max(lower, center + tail - GUARD), min(upper, center + tail / (1 - beta) + GUARD)

    def passes(self, beta, cap):
        self.queries += 1
        if 1 / (1 - beta * self.hits[self.order[0]]) - GUARD > cap:
            return False
        for member in self.order:
            upper = 1 + beta * self.hits[member] / (1 - beta) + GUARD
            if upper <= cap:
                break
            lower = 1 / (1 - beta * self.hits[member]) - GUARD
            lower, upper = self.cached_bounds(member, beta, lower, upper)
            if lower <= cap < upper:
                lower, upper = self.cg_interval(member, beta, lower, upper)
            assert lower <= upper + GUARD
            if lower > cap or (upper > cap and self.solve(member, beta) > cap):
                return False
        return True


class DirectSearch(Search):
    def passes(self, beta, cap):
        self.queries += 1
        return all(self.solve(member, beta) <= cap for member in self.order)


def solve_design(catalogue, material, cap, method):
    start = perf_counter_ns()
    if method == "anchor":
        search = AnchoredSearch(catalogue, material, cap)
        index, _ = bisection(search, cap, SCALE, True)
    elif method == "direct":
        search = DirectSearch(catalogue, material, "cached")
        index, _ = bisection(search, cap, SCALE, False)
    elif method == "cg":
        search = CGSearch(catalogue, material)
        index, _ = bisection(search, cap, SCALE, True)
    else:
        search = Search(catalogue, material, "moments")
        if method == "moment_inverse":
            index, _ = invert(search, cap, SCALE, True)
        else:
            index, _ = bisection(search, cap, SCALE, True)
    elapsed_ns = perf_counter_ns() - start
    assert 0 <= index <= LAST and search.queries <= 11
    return dict(grid_index=index, queries=search.queries, exact=search.exact,
                rhs=search.rhs, products=search.products, energies=search.energies,
                search_ns=elapsed_ns)


def read_windows(development):
    raw = reservoir()
    strips = ("development",) if development else ("holdout_a", "holdout_b")
    layers = DEVELOPMENT if development else range(1, 86)
    for strip in strips:
        y, x = STRIPS[strip]
        for layer in layers:
            horizontal = raw[:2, layer - 1, y:y + 32, x:x + 16]
            tile = horizontal[0]
            assert np.array_equal(tile, horizontal[1]) and np.all(np.isfinite(tile) & (tile > 0))
            digest = sha256(tile.astype("<f8").tobytes()).hexdigest()
            material = np.repeat(tile, 2, axis=1) / np.sqrt(tile.min() * tile.max())
            yield strip, layer, digest, material


def pressures(catalogue, material, index, solve, nominal):
    beta = index / SCALE
    return np.array([solve(material * (1 - beta * (mask < 1))) / nominal
                     for mask in catalogue.mask])


def boundary(catalogue, independent, material, cap, index):
    start = perf_counter_ns()
    nominal = independent.pressure(material)
    head_pass = pressures(catalogue, material, index, independent.pressure, nominal)
    accepted = head_pass.max()
    verification_ns = perf_counter_ns() - start
    other = catalogue.flow.pressure(material)
    assert abs(nominal / other - 1) <= GUARD
    flow_pass = pressures(catalogue, material, index, catalogue.flow.pressure, other)
    np.testing.assert_allclose(head_pass, flow_pass, rtol=0, atol=GUARD)
    assert max(accepted, flow_pass.max()) <= cap
    result = dict(pass_head=f"{accepted:.12f}", pass_flow=f"{flow_pass.max():.12f}",
                  next_head="", next_flow="")
    if index < LAST:
        head_next = pressures(catalogue, material, index + 1, independent.pressure, nominal)
        flow_next = pressures(catalogue, material, index + 1, catalogue.flow.pressure, other)
        np.testing.assert_allclose(head_next, flow_next, rtol=0, atol=GUARD)
        assert min(head_next.max(), flow_next.max()) > cap
        result.update(next_head=f"{head_next.max():.12f}", next_flow=f"{flow_next.max():.12f}")
    return result, verification_ns


def check_saved(path, rows, ignore=(), first_repeat=False):
    with path.open(newline="") as stream:
        saved = [r for r in csv.DictReader(stream) if not first_repeat or r["repeat"] == "0"]
    fields = tuple(k for k in rows[0] if k not in ignore)
    assert len(saved) == len(rows), path
    for old, new in zip(saved, rows, strict=True):
        assert all(old[k] == str(new[k]) for k in fields), (path, old, new)


def run(development, verify, resume=False):
    start = process_time()
    catalogue, independent = Catalogue(32), Independent(32)
    rows, boundaries = [], []
    record_progress = not development and not verify
    complete = {}
    if record_progress:
        PROGRESS.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            with PROGRESS.open() as stream:
                for line in stream:
                    key, saved_rows, saved_boundaries = json.loads(line)
                    assert tuple(key) not in complete
                    complete[tuple(key)] = saved_rows, saved_boundaries
        else:
            with PROGRESS.open("x"):
                pass
    for strip, layer, digest, material in read_windows(development):
        key = strip, layer, digest
        if key in complete:
            saved_rows, saved_boundaries = complete.pop(key)
            rows.extend(saved_rows)
            boundaries.extend(saved_boundaries)
            continue
        first_row, first_boundary = len(rows), len(boundaries)
        for cap_index, cap in enumerate(CAPS):
            trials = []
            for repeat in range(1 if development or verify else 5):
                offset = (layer + cap_index + repeat) % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    try:
                        result = solve_design(catalogue, material, cap, method)
                    except (AssertionError, ArithmeticError) as error:
                        raise RuntimeError((strip, layer, cap, method, repeat)) from error
                    trials.append(dict(repeat=repeat, method=method, **result))
            designs = {trial["grid_index"] for trial in trials}
            assert len(designs) == 1, (strip, layer, cap, designs)
            index, = designs
            try:
                pressures, verification_ns = boundary(catalogue, independent, material, cap, index)
            except AssertionError as error:
                raise RuntimeError((strip, layer, cap, index, "independent boundary")) from error
            common = dict(strip=strip, layer=layer, sha256=digest, cap=cap)
            boundaries.append(dict(**common, grid_index=index, **pressures))
            rows.extend(dict(**common, **trial, verification_ns=verification_ns) for trial in trials)
        if record_progress:
            with PROGRESS.open("a") as stream:
                stream.write(json.dumps((key, rows[first_row:], boundaries[first_boundary:])) + "\n")
            if layer % 10 == 0 or layer == 85:
                print(f"{strip} layer {layer}, {process_time() - start:.1f} CPU seconds", flush=True)
        if process_time() - start > (60 if development else HOLDOUT_CPU_SECONDS):
            raise RuntimeError(f"CPU budget exhausted after {strip} layer {layer}. "
                               f"Checkpoint: {PROGRESS}")
    assert not complete and len(boundaries) == (32 if development else 340)
    if verify:
        check_saved(TRUTH, boundaries)
        check_saved(TIMINGS, rows, ("search_ns", "verification_ns"), first_repeat=True)
    elif not development:
        archive(TIMINGS, rows)
        archive(TRUTH, boundaries)
    print(f"Checked {len(boundaries)} designs and {len(rows)} searches in "
          f"{process_time() - start:.2f} CPU seconds.", flush=True)


def summarize():
    groups = {}
    with TIMINGS.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["layer"]), row["strip"], row["cap"], row["method"])
            groups.setdefault(key, []).append(row)
    counters = np.zeros((len(METHODS), 4), dtype=np.int64)
    search, total = (np.zeros((85, len(METHODS))) for _ in range(2))
    for (layer, _, _, method), samples in groups.items():
        position = METHODS.index(method)
        time = median(int(row["search_ns"]) for row in samples)
        search[layer - 1, position] += time
        total[layer - 1, position] += time + int(samples[0]["verification_ns"])
        counters[position] += [int(samples[0][field]) for field in ("queries", "exact", "rhs", "energies")]
    for method, core, end_to_end, counts in zip(METHODS, search.sum(0), total.sum(0), counters, strict=True):
        print(f"{method:>14} {core / 1e9:.6f} s search, {end_to_end / 1e9:.6f} s verified, "
              f"{counts.tolist()} queries/exact/RHS/anchors")
    rng = np.random.default_rng(641002)
    for name, times in (("search", search), ("verified", total)):
        blocks = times.reshape(17, 5, len(METHODS)).sum(axis=1)
        tarbert = blocks[rng.integers(0, 7, size=(10_000, 7))].sum(axis=1)
        upper_ness = blocks[rng.integers(7, 17, size=(10_000, 10))].sum(axis=1)
        draws = tarbert + upper_ness
        interval = np.quantile(1 - draws[:, 0] / draws[:, 1:].min(axis=1), [.05, .95])
        sums = times.sum(axis=0)
        print(f"{name} reduction against fastest control "
              f"{1 - sums[0] / sums[1:].min():.3%}, "
              f"90% block interval [{interval[0]:.3%}, {interval[1]:.3%}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        run(args.development, args.verify, args.resume)
