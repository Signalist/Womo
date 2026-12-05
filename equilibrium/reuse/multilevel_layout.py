"""Verify sharp limiting regret for multilevel installations in a parallel network."""

import argparse
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product
from math import comb, factorial, prod
from pathlib import Path

from multilevel_marginals import strip_proper_marginals
from pair_exact import header, loss, pressure_by_assembly
from saigup_inlet import ROOT
from saigup_layout_transfer import optimize_path, write_rows
from wide_budget import enumerate_layouts


ERRORS = (F(0), F(1, 400))
FIXTURES = {2: (3, 8), 3: (3,), 4: (3,)}
LIMIT_GRID = (8, 32, 128, 512, 2048)
GUARD = F(5, 4)


def histograms(n, total, low=0):
    if n == 1:
        yield (total,)
        return
    for first in range(low, total // n + 1):
        for tail in histograms(n - 1, total - first, first):
            yield (first, *tail)


def multiplicity(word):
    return factorial(len(word)) // prod(factorial(c) for c in Counter(word).values())


def composition_count(dimensions, total):
    return comb(total + dimensions - 1, dimensions - 1) if total >= 0 else 0


def analytic_gap(n, h):
    """Sentinel supports are disjoint, so the variation terms add exactly."""
    first, second = [composition_count(n, k) for k in (h, h + 1)]
    correction = 0
    for dropped in range(1, n):
        distance = 0
        for s in range(h + 2):
            delta = (
                composition_count(dropped, h - s) * second
                - composition_count(dropped, h + 1 - s) * first
            )
            distance += composition_count(n - dropped, s) * abs(delta)
        correction += comb(n, dropped) * distance
    return F(2 * first * second, 2 * first * second + correction)


def centered_laws(n, h):
    residual = Counter()
    for level, sign in ((h, 1), (h + 1, -1)):
        for word in histograms(n, level):
            residual[word] = F(sign * multiplicity(word), composition_count(n, level))
    corrected = strip_proper_marginals(residual, h + 2, n)
    normalizer = sum(w for w in corrected.values() if w > 0)
    gap = analytic_gap(n, h)
    assert normalizer == 1 / gap and sum(corrected.values()) == 0

    plus, minus = Counter(), Counter()
    for word, weight in corrected.items():
        z = tuple(2 * n * v - (2 * h + 1) for v in word)
        reflected = tuple(-v for v in reversed(z))
        if weight > 0:
            plus[z] += weight * gap / 2
            minus[reflected] += weight * gap / 2
        elif weight < 0:
            minus[z] -= weight * gap / 2
            plus[reflected] -= weight * gap / 2

    def deletion(law):
        marginal = Counter()
        for word, weight in law.items():
            for j in range(len(word)):
                marginal[word[:j] + word[j+1:]] += weight / n
        return marginal

    assert sum(plus.values()) == sum(minus.values()) == 1
    assert deletion(plus) == deletion(minus)
    for world, expected in ((plus, (1 + gap) / 2), (minus, (1 - gap) / 2)):
        assert sum(p for word, p in world.items() if sum(word) < 0) == expected
        assert all(sum(word) != 0 for word in world)
    return plus, minus


class Circuit:
    def __init__(self, width, budget, h, error):
        self.width = width
        self.budget = budget
        self.h = h
        self.error = error
        self.n = 2 * width
        self.length = self.n * ((budget + 1) // 2)
        guard = ((0, 0),) * self.length
        train = tuple((i % self.n, 1) for i in range(self.length))
        mirror = tuple((idx, -sign) for idx, sign in train)
        self.ports = guard + train + ((0, 0),) + mirror + guard
        self.total_mass = 2 * self.length + (2 * self.length + 1) * GUARD
        self.factor = (1 + error) / (1 - error)
        scale = h + 2
        self.step = F(1, 16 * width * scale**2)
        self.x = self.factor * width / self.total_mass
        self.cutoff = 2 * loss(self.x)
        self.cap = 1 / (1 - self.cutoff)

        d = self.factor * self.step / self.total_mass
        slope = self.x * (2 + self.x) / (1 + self.x)**2
        remainder = 2 * (d * width * scale)**2
        self.margin = d * slope / 2 - remainder
        self.slice_band = d * slope / 2 + remainder
        assert self.margin > 0
        assert (self.n - 1) * self.step * scale < GUARD - 1
        assert self.step * scale < GUARD - 1
        assert 1 - self.factor * GUARD * budget * width / self.total_mass > F(7, 10)
        assert 2 * loss(GUARD / self.total_mass) < self.cutoff < loss(F(7, 10))
        assert loss(GUARD * self.x) < self.cutoff

    def flow(self, word, ports=None):
        if ports is None:
            ports = self.ports
        return tuple(
            (1 + self.step * F(sign * word[index], 2 * self.n)) / self.total_mass
            if sign else GUARD / self.total_mass for index, sign in ports
        )

    def train_layout(self, reflected=False):
        start = self.length + (self.length + 1) * reflected
        return tuple(
            tuple(range(i, i + self.width))
            for i in range(start, start + self.budget * self.width, self.width)
        )

    def bound_reward(self, probability):
        """Use reward one as an upper bound at each narrow boundary."""
        def reward(i, left, right):
            internal = max(0, right - 1)
            if not (left and right):
                return internal
            if left < self.width or right < self.width:
                return internal + 1
            pattern = self.ports[i-left:i+right]
            signs = {sign for _, sign in pattern}
            if signs == {1}:
                return internal + probability
            if signs == {-1}:
                return internal + 1 - probability
            assert 0 in signs
            return internal
        return reward

    def find_best(self, reward):
        return max(
            optimize_path(len(self.ports), k, tuple(range(1, self.width + 1)), reward)[0]
            for k in range(self.budget + 1)
        )

    def check_cutoffs(self, laws):
        """Every histogram and unique full half-sum has the specified verdict."""
        for word in set(laws[0]) | set(laws[1]):
            flow = self.flow(word)
            assert sum(flow) == 1 and min(flow) > 0
            total = sum(word)
            half_sums = {sum(group) for group in combinations(word, self.width)}
            for side, sign in product(half_sums, (1, -1)):
                def mass(value):
                    return self.x + self.factor * self.step * F(sign * value, 2 * self.n) / self.total_mass
                possible = loss(mass(side)) + loss(mass(total - side))
                assert (possible < self.cutoff) == (sign * total < 0)
                assert abs(possible - self.cutoff) >= self.margin

    def actual_reward(self, law):
        full = []
        for word, p in law.items():
            group = set(permutations(word))
            full.extend((w, p / len(group)) for w in group)

        @cache
        def crossing(left, right):
            return sum(
                p for word, p in full
                if loss(self.factor * sum(self.flow(word, left)))
                + loss(self.factor * sum(self.flow(word, right))) <= self.cutoff
            )

        def reward(i, l, r):
            internal = max(0, r - 1)
            if not (l and r):
                return internal
            return internal + crossing(self.ports[i-l:i], self.ports[i:i+r])
        return reward


def value(layout, reward):
    score, previous_end, left = F(0), -1, 0
    for group in layout:
        i = group[0]
        score += reward(i, left if i == previous_end else 0, len(group))
        previous_end, left = i + len(group), len(group)
    return score


def best_scores(circuit, gap, laws=None):
    informed = circuit.budget * (circuit.width - 1) + (circuit.budget - 1) * (1 + gap) / 2
    midpoint = circuit.budget * (circuit.width - 1) + F(circuit.budget - 1, 2)
    probabilities = ((1 + gap) / 2, (1 - gap) / 2, F(1, 2))
    for i, (probability, expected) in enumerate(zip(probabilities, (informed, informed, midpoint))):
        reward = circuit.bound_reward(probability)
        train = circuit.train_layout(reflected=i == 1)
        assert value(train, reward) == circuit.find_best(reward) == expected
        if laws and circuit.width == circuit.budget == 2:
            law = laws[i] if i < 2 else {
                w: (laws[0][w] + laws[1][w]) / 2 for w in laws[0].keys() | laws[1].keys()
            }
            exact = circuit.actual_reward(law)
            assert value(train, exact) == max(
                value(layout, exact) for layout in enumerate_layouts(
                    len(circuit.ports), circuit.budget, circuit.width
                )
            ) == expected
    return informed, midpoint


def verify_report_pair(true, layout, j, error, lower_cap, upper_cap):
    """Check an opposite pressure verdict at the same admissible report."""
    factor = (1 + error) / (1 - error)
    hit = {j, j + 1}
    read = {i for group in layout for i in group}
    completion = [F(0)] * len(true)
    for group in layout:
        affected = hit.intersection(group)
        assert len(affected) <= 1
        i = next(iter(affected), group[0])
        completion[i] = sum(true[k] for k in group) * (factor if affected else 1)
    free = min(hit - read or set(range(len(true))) - read)
    completion[free] = 1 - sum(completion)
    excess = loss(completion[j]) + loss(completion[j+1]) - (1 - 1 / upper_cap)
    assert excess > 0
    blend = min(F(1, 10**6), excess / 8)
    positive = tuple(a + blend * (b - a) for a, b in zip(completion, true, strict=True))
    for q in (true, positive):
        assert min(q) > 0 and sum(q) == 1
        pressure_by_assembly(q, j)
    for group in layout:
        z, alt = [sum(q[i] for i in group) for q in (true, positive)]
        report = (1 + error) * z
        assert abs(report - alt) <= error * alt
    before, after = (header(q, j) for q in (true, positive))
    assert before < lower_cap <= upper_cap < after
    return before, after


def pressure_witness(circuit, law, target_kind):
    word = min((word for word in law if sum(word) > 0), key=sum)
    true = circuit.flow(word)
    layout = circuit.train_layout()
    j = layout[0][-1] if target_kind == "crossing" else 0
    before, after = verify_report_pair(true, layout, j, circuit.error, circuit.cap, circuit.cap)
    return (
        circuit.width, circuit.budget, circuit.h, float(circuit.error), target_kind, j,
        str(before), str(circuit.cap), str(after),
    )


def run(output):
    finite, scaling, witnesses = [], [], []
    for width, slices in FIXTURES.items():
        n = 2 * width
        binary_gap = F(comb(n - 1, width - 1), 2**(n - 1))
        for h in slices:
            laws = centered_laws(n, h)
            gap = analytic_gap(n, h)
            for budget, error in product((2, 5), ERRORS):
                circuit = Circuit(width, budget, h, error)
                circuit.check_cutoffs(laws)
                informed, mean = best_scores(circuit, gap, laws)
                regret = informed - mean
                assert regret == (budget - 1) * gap / 2
                for kind in ("crossing", "unread"):
                    witnesses.append(pressure_witness(circuit, laws[1], kind))
                finite.append((
                    width, budget, h, float(error), len(laws[0]), len(laws[1]), str(gap),
                    str(informed), str(mean), str(regret),
                    float(circuit.margin / circuit.cutoff), float(circuit.slice_band / circuit.cutoff),
                ))
        for h in LIMIT_GRID:
            gap = analytic_gap(n, h)
            for budget, error in product((2, 5), ERRORS):
                circuit = Circuit(width, budget, h, error)
                informed, mean = best_scores(circuit, gap)
                scaling.append((
                    width, budget, h, float(error), float(gap), float(informed - mean),
                    float(gap / binary_gap), float(circuit.cap - 1),
                    float(circuit.slice_band / circuit.cutoff)
                ))
    write_rows(output / "multilevel-layout-finite.csv",
               "width budget slice error support_plus support_minus gap informed midpoint regret "
               "relative_loss_margin relative_slice_band", finite)
    write_rows(output / "multilevel-layout-limit.csv",
               "width budget slice error gap regret over_binary cap_increase relative_slice_band", scaling)
    write_rows(output / "multilevel-layout-pressure.csv",
               "width budget slice error case target true_pressure cap compatible_pressure", witnesses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    run(parser.parse_args().output)
