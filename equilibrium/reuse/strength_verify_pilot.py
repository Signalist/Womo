"""Development pilot with at most 60 CPU seconds, no final-strip access."""

from collections import defaultdict
from time import perf_counter_ns, process_time

import numpy as np

from fixed_geometry import nominal_field
from strength_design import Catalogue, Independent
from strength_frontier import GUARD
from strength_transfer import CAPS, LAST, SCALE, pressures, read_windows, solve_design


def verify(independent, material, beta, cap, mask, cross_location):
    start = perf_counter_ns()
    nominal, field = nominal_field(independent, material)
    flat_masks = mask.reshape(len(mask), -1)
    hits = flat_masks @ field.ravel()
    lower = 1 / (1 - beta * hits) - GUARD
    upper = 1 + beta / (1 - beta) * hits + GUARD
    exact = 0
    for j in np.argsort(-hits, kind="stable"):
        if np.any(lower > cap):
            return False, exact, perf_counter_ns() - start
        if upper[j] <= cap:
            continue
        changed = material * (1 - beta * mask[j])
        if cross_location:
            value, work = nominal_field(independent, changed)
            q = work.ravel()
            active = flat_masks[j]
            overlap = flat_masks @ (active * q)
            incoming = np.maximum(0., flat_masks @ q - overlap)
            saved = active @ q
            scale = value / nominal
            primal = 1 + beta * saved / (1 - beta) - beta * (incoming + overlap / (1 - beta))
            dual = 1 - beta * saved + beta / (1 - beta) * (incoming + (1 - beta) * overlap)
            lower = np.maximum(lower, scale / primal - GUARD)
            upper = np.minimum(upper, scale * dual + GUARD)
        else:
            value = independent.pressure(changed)
        lower[j] = upper[j] = value / nominal
        assert np.all(lower <= upper + GUARD)
        exact += 1
    return not np.any(lower > cap), exact, perf_counter_ns() - start


def run():
    catalogue, independent = Catalogue(32), Independent(32)
    mask = (catalogue.mask < 1).astype(float)
    count, elapsed = defaultdict(int), defaultdict(int)
    start = process_time()
    for strip, layer, digest, material in read_windows(True):
        for cap in CAPS:
            found = solve_design(catalogue, material, cap, "moment_bisect")
            assert found["grid_index"] < LAST
            for offset, expected in ((0, True), (1, False)):
                index = found["grid_index"] + offset
                now = perf_counter_ns()
                reference = pressures(catalogue, material, index, independent.pressure,
                                      independent.pressure(material))
                assert (reference.max() <= cap) == expected
                elapsed[offset, "full"] += perf_counter_ns() - now
                count[offset, "full"] += 33
                for mode in ("nominal", "cross_location"):
                    status, exact, duration = verify(independent, material, index / SCALE, cap, mask,
                                                     mode == "cross_location")
                    assert status == expected, (layer, cap, index, mode)
                    elapsed[offset, mode] += duration
                    count[offset, mode] += exact
        assert process_time() - start < 60
    assert dict(count) == {(0, "full"): 1056, (0, "nominal"): 43, (0, "cross_location"): 43,
                           (1, "full"): 1056, (1, "nominal"): 32, (1, "cross_location"): 32}
    for (offset, mode), calls in count.items():
        boundary = "next" if offset else "returned"
        print(f"{boundary:>8} {mode:>14} {calls:>4} exact solves, "
              f"{elapsed[offset, mode] / 1e9:.6f} seconds")


if __name__ == "__main__":
    run()
