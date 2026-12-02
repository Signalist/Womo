"""Verify the information order of the exact conservation decoder."""

import argparse
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

from pair_exact import ERROR_FACTOR, header, loss, pressure_by_assembly
from saigup_inlet import ROOT
from saigup_layout_transfer import write_rows


BUDGETS = (4, 8, 16, 32, 64, 128)


def flows(bits):
    size = len(bits)
    return [F(1 + x, 4 * size) for x in bits] + [F(2 - x, 4 * size) for x in bits] + [F(1, 8)] * 2


def loss_cap(size):
    threshold = (size + 1) // 2
    return loss(F(3, 4) - F(threshold, 4 * size) + F(3, 16 * size))


def score_classes(size, factor):
    """Sum exact class multiplicities without enumerating repeated bit patterns."""
    cap = loss_cap(size)
    totals = [0, 0]
    boundary_changes = set()
    unread_changes = set()
    for k in range(size + 1):
        # Two observed branches have independent largest compatible readings.
        for left, right in product((0, 1), repeat=2):
            if 0 <= k - left - right <= size - 2:
                assert loss(factor * F(1 + left, 4 * size)) + loss(factor * F(1 + right, 4 * size)) < cap
        residual = 1 - F(size + k, 4 * size) / factor
        unread_certified = loss(residual) < cap
        if unread_certified != (k >= (size + 1) // 2):
            unread_changes.add(k)
        for bit in (0, 1):
            if 0 <= k - bit <= size - 1:
                boundary_certified = loss(F(1 + bit, 4 * size) / factor) + loss(residual) < cap
                if boundary_certified != (k >= (size + 1) // 2):
                    boundary_changes.add(k)
                count = size - 1 + boundary_certified + (size + 1) * unread_certified
                totals[k % 2] += comb(size - 1, k - bit) * count
    means = [F(total, 2 ** (size - 1)) for total in totals]
    return means, sorted(boundary_changes), sorted(unread_changes)


def verify_assemblies():
    size = 8
    cap = 1 / (1 - loss_cap(size))
    checked = 0
    for high in (size // 2 - 1, size // 2):
        for last in (0, 1):
            bits = [1] * (high - last) + [0] * (size - 1 - high + last) + [last]
            q = flows(bits)
            assert sum(q) == 1 and all(0 < x < 1 for x in q)
            residual = sum(q[size:])
            for j in range(size - 1, len(q) - 1):
                target = max(size, j)
                completion = q[:size] + [F(0)] * (size + 2)
                completion[target] = residual
                assert (header(completion, j) < cap) == (high == size // 2)
                # Move toward the original state to produce strictly positive resistances.
                positive = [x + (y - x) / 10**6 for x, y in zip(completion, q, strict=True)]
                assert positive[:size] == q[:size] and sum(positive) == 1 and min(positive) > 0
                assert header(q, j) < cap
                assert (header(positive, j) < cap) == (high == size // 2)
                pressure_by_assembly(q, j)
                pressure_by_assembly(positive, j)
                checked += 2
    return checked


def run(out):
    checked = verify_assemblies()
    rows = []
    for size in BUDGETS:
        exact, boundary, unread = score_classes(size, F(1))
        expected = F((size + 2) * comb(size - 1, (size + 1) // 2 - 1), 2 ** (size - 1))
        assert not boundary and not unread and abs(exact[0] - exact[1]) == expected
        robust, boundary, unread = score_classes(size, ERROR_FACTOR)
        rows.append((
            size, 2 * size + 2, float(1 / (1 - loss_cap(size))), float(exact[0]), float(exact[1]),
            float(expected), float(robust[0]), float(robust[1]), float(abs(robust[0] - robust[1])),
            "|".join(map(str, boundary)), "|".join(map(str, unread)), checked if size == 8 else 0,
        ))
    write_rows(
        out,
        "meters ports pressure_cap even_exact odd_exact exact_gap even_robust odd_robust "
        "robust_gap boundary_changed_high_counts unread_changed_high_counts pressure_assemblies",
        rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "conservation-order.csv")
    run(parser.parse_args().output)
