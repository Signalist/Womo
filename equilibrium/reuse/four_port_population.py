"""Verify indistinguishable three-port commissioning laws on a physical network."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

import numpy as np

from saigup_inlet import ROOT, fixed_flux, fixed_head
from saigup_layout_transfer import PRIMARY, write_rows
from saigup_meter_error import PairEnvelope, bounds, decisions


def module(parity):
    for bits in product((1, 9), repeat=4):
        if bits.count(9) % 2 == parity:
            yield (*bits, *(10 - v for v in bits))


def population(first):
    return [left + right for left, right in product(module(first), module(1 - first))]


def verify(out):
    m = 16
    states = [population(i) for i in (0, 1)]
    for indices in combinations(range(m), 3):
        marginals = [Counter(tuple(q[i] for i in indices) for q in law) for law in states]
        assert marginals[0] == marginals[1]
    src = m
    a = np.r_[np.full(m, src), np.arange(m)]
    b = np.r_[np.arange(m), np.full(m, src + 1)]
    cap = 1 + F(2, m * m)
    counts = []
    for first, law in enumerate(states):
        for numbers in law:
            q = [F(x, 80) for x in numbers]
            assert sum(q) == 1
            g = np.r_[np.ones(m), [float(v / (1 - v)) for v in q]]
            head, _ = fixed_flux(a, b, g, src)
            np.testing.assert_allclose(head[src] - head[:m], np.array(q, dtype=float), rtol=0, atol=1e-12)
            truth = []
            for j in range(m - 1):
                pressure = 1 / (1 - sum(v * v / (1 + v) for v in q[j : j + 2]))
                changed = g.copy()
                changed[j : j + 2] *= 0.5
                ff, _ = fixed_flux(a, b, changed, src)
                np.testing.assert_allclose(
                    [ff[src], fixed_head(a, b, changed, src)], float(pressure), atol=1e-12, rtol=0
                )
                truth.append(1 if pressure <= cap else -1)
            for start in (0, 8):
                groups = [(start, start + 1), (start + 2, start + 3)]
                sums = [sum(q[k] for k in group) for group in groups]
                # With two measured pairs their upper masses leave enough spare
                # unmeasured flow for each local endpoint to be attained.
                ratio = F(401, 399)
                assert sum(sums) * ratio < 1 - F(1, 8)
                expected = np.zeros(m - 1, dtype=int)
                for offset, z in zip((0, 2), sums, strict=True):
                    if z == F(2, 80):
                        assert 1 + (ratio * z) ** 2 < cap
                        expected[start + offset] = 1
                    elif z == F(18, 80):
                        assert 1 / (1 - (z / ratio) ** 2 / 4) > cap
                        expected[start + offset] = -1
                if all(z == F(2, 80) for z in sums):
                    assert 1 + sum((ratio * z) ** 2 for z in sums) < cap
                    expected[start + 1] = 1
                # Bracket all reports by the exact-read and all-report energy envelopes.
                z = np.asarray(sums, dtype=float)
                decoder = PairEnvelope(m, groups)
                for lo, hi in ((z, z), bounds(z, PRIMARY, "relative", True)):
                    verdict = decisions(decoder, lo, hi, 1.0, 1.0, float(cap))[0]
                    assert np.array_equal(verdict, expected)
                assert np.all((expected == 0) | (expected == truth))
                counts.append(
                    (
                        first,
                        "".join("1" if k == 9 else "0" for k in numbers),
                        start,
                        int((expected == 1).sum()),
                        int((expected == -1).sum()),
                        np.count_nonzero(expected),
                    )
                )
    for parity in (0, 1):
        for start in (0, 8):
            group = [r[-1] for r in counts if r[0] == parity and r[2] == start]
            assert F(sum(group), len(group)) == (F(9, 8) if parity == start // 8 else 1)
    write_rows(out, "first_parity state layout_start pass reject certified", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "four-port-population.csv")
    verify(parser.parse_args().output)
