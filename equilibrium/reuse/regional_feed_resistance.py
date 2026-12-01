"""Exact pressure and finite-tolerance checks with separate regional feed resistors."""
import csv
from fractions import Fraction as F
from itertools import product
from math import ceil, floor
from pathlib import Path

from regional_parallel_switch import COLUMNS


Q, R, BETA = F(3, 5), F(2, 5), F(1, 2)
REGIONS = (Q, R)
TARGET = F(6522, 10**7)
FOOTPRINTS = tuple(tuple(start <= col <= start + 1 for col in COLUMNS)
                   for start in range(-1, max(COLUMNS) + 1))


def loss(hit, total, feed):
    return BETA * hit * (1 - feed) / (1 - feed * BETA * hit / total)


def invert(value, total, feed):
    return value / (BETA * (1 - feed + feed * value / total))


def root(left, right, nonnegative, steps=32):
    assert not nonnegative(left) and nonnegative(right)
    for _ in range(steps):
        middle = (left + right) / 2
        if nonnegative(middle):
            right = middle
        else:
            left = middle
    return (left + right) / 2


def balance(c, feeds):
    local, remote = feeds
    left_loss = loss(c, Q, local)
    if left_loss >= loss(R, R, remote):
        return F(0)
    return root(F(0), R / 2,
                lambda x: left_loss + loss(x, R, remote) >= loss(R - x, R, remote))


def crossover(feeds):
    local, remote = feeds

    def above(c):
        x = balance(c, feeds)
        penalty = max(loss(c, Q, local) + loss(x, R, remote), loss(R - x, R, remote))
        return penalty >= loss(Q - c, Q, local)

    return F(0) if above(F(0)) else root(F(0), Q, above)


def policy(read, value, feeds, split, remote_split):
    if read == 0:
        a = value
        c = min(split, Q - a)
        b, x = Q - a - c, remote_split
    elif read == 1:
        b = value
        c = min(split, (Q - b) / 2)
        a, x = Q - b - c, remote_split
    else:
        c = value
        a, b, x = Q - c, F(0), balance(c, feeds)
    return a, b, c, x, R - x


def direct_pressures(state, feeds):
    assert min(state) >= 0 and sum(state[:3]) == Q and sum(state[3:]) == R
    totals = []
    for footprint in FOOTPRINTS:
        conductance = F(0)
        for start, stop, total, feed in zip((0, 3), (3, 5), REGIONS, feeds, strict=True):
            internal = sum(state[j] * (1 - BETA if footprint[j] else 1) / (1 - feed)
                           for j in range(start, stop))
            conductance += 1 / (feed / total + 1 / internal)
        totals.append(1 / conductance)
    return totals


def check_pressure(state, feeds):
    direct = direct_pressures(state, feeds)
    for footprint, pressure in zip(FOOTPRINTS, direct, strict=True):
        h_local = sum(share for share, mask in zip(state[:3], footprint[:3], strict=True) if mask)
        h_remote = sum(share for share, mask in zip(state[3:], footprint[3:], strict=True) if mask)
        drop = loss(h_local, Q, feeds[0]) + loss(h_remote, R, feeds[1])
        assert pressure == 1 / (1 - drop)
    a, _, c, x, y = state
    l_feed, r_feed = feeds
    maximum = max(loss(Q - a, Q, l_feed), loss(Q - c, Q, l_feed),
                  loss(c, Q, l_feed) + loss(x, R, r_feed), loss(y, R, r_feed))
    assert max(direct) == 1 / (1 - maximum)
    return max(direct)


def witnesses(feeds, split, remote_split):
    edge = Q - split
    saturation = invert(loss(R, R, feeds[1]), Q, feeds[0])
    rounded = ((split, edge), (F(0), edge - split), (split, saturation))
    for read, proposed in enumerate(rounded):
        replies = tuple(h.limit_denominator(10**8) for h in proposed)
        assert 0 <= replies[0] < replies[1] < Q
        pressures = tuple(check_pressure(policy(read, h, feeds, split, remote_split), feeds)
                          for h in replies)
        yield read, replies, pressures


def excludes(read, replies, upper_pressures, feeds, tolerance):
    l_feed, r_feed = feeds
    projected = []
    for value, upper in zip(replies, upper_pressures, strict=True):
        limit = 1 - 1 / (upper + tolerance)
        x_min = max(0, R - invert(limit, R, r_feed))
        if read == 2:
            x_max = invert(limit - loss(value, Q, l_feed), R, r_feed)
            projected.append((x_min, min(R, x_max)))
        else:
            c_min = max(0, Q - invert(limit, Q, l_feed))
            c_max = invert(limit - loss(x_min, R, r_feed), Q, l_feed)
            assert c_min <= c_max
            residual = Q - value
            if read == 0:
                interval = (max(0, residual - c_max), min(residual, residual - c_min))
            else:
                interval = (c_min, min(residual, c_max))
            projected.append(tuple(share / residual for share in interval))
    assert all(lo <= hi for lo, hi in projected)
    if read == 2:
        decreasing = (Q - replies[1]) / (Q - replies[0])
        return decreasing * projected[0][0] > projected[1][1]
    return max(p[0] for p in projected) > min(p[1] for p in projected)


def check(feeds):
    left, right = feeds
    remote_impact = loss(R, R, right)
    below = remote_impact <= loss(Q / 2, Q, left)
    condition = loss(Q / 2, Q, left) < remote_impact < loss(Q, Q, left)
    split = crossover(feeds)
    remote_split = balance(split, feeds)
    for read in range(3):
        for j in range(33):
            value = Q * j / 32
            check_pressure(policy(read, value, feeds, split, remote_split), feeds)
            if below:
                shares = ((value, 0, Q - value, 0, R),
                          ((Q - value) / 2, value, (Q - value) / 2, 0, R),
                          (Q - value, 0, value, 0, R))
                ideal = max(Q - shares[read][0], Q - shares[read][2])
                assert check_pressure(shares[read], feeds) == 1 / (1 - loss(ideal, Q, left))
    bounds = ['', '', '']
    target_certified = False
    if condition:
        tests = list(witnesses(feeds, split, remote_split))
        assert all(excludes(read, replies, upper, feeds, F(0)) for read, replies, upper in tests)
        target_certified = all(excludes(read, replies, upper, feeds, TARGET)
                               for read, replies, upper in tests)
        for read, replies, upper in tests:
            fn = lambda tolerance: not excludes(read, replies, upper, feeds, tolerance)
            gap_approx = root(F(0), F(1), fn, steps=40)
            safe = floor(gap_approx * 10**9) - 1
            assert excludes(read, replies, upper, feeds, F(safe, 10**9))
            bounds[read] = safe
    state = 'switch' if condition else 'all affine optimal' if below else 'outside sufficient condition'
    return [str(left), str(right), state, *bounds, int(target_certified)]



def boundary_middle_upper():
    """Resolve the one grid point left open by the preregistered lower witnesses."""
    remote_feed = F(39, 100)
    c_upper = F(7481, 25000)
    plateau_lower = loss(Q - c_upper, Q, 0)
    required_x = max(0, R - invert(plateau_lower, R, remote_feed))
    assert loss(c_upper, Q, 0) + loss(required_x, R, remote_feed) > plateau_lower
    x_constant = F(1, 400)
    extra = max(loss(Q / 2, Q, 0) + loss(x_constant, R, remote_feed),
                loss(R - x_constant, R, remote_feed))
    bound = 1 / (1 - extra) - 1 / (1 - plateau_lower)
    safe = ceil(bound * 10**9)
    assert 0 < F(safe, 10**9) < TARGET
    return safe


def main():
    levels = (F(0), F(1, 10), F(1, 5), F(3, 10), F(39, 100))
    settings = [*product(levels, repeat=2), (F(0), F(2, 5)), (F(1, 2), F(0)), (F(0), F(1, 2))]
    rows = [check(feeds) for feeds in settings]
    middle_upper = boundary_middle_upper()
    output = Path(__file__).with_name('regional-feed-resistance.csv')
    with output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('local_feed_fraction', 'remote_feed_fraction', 'classification',
                         'read0_lower_ppb', 'read1_lower_ppb', 'read2_lower_ppb', 'all_at_target',
                         'read1_affine_upper_ppb'))
        for row in rows:
            upper = middle_upper if row[:2] == ['0', '39/100'] else ''
            writer.writerow([*row, upper])
    print('Exact direct pressure check at each original footprint over 28 feed settings.')
    print(sum(row[-1] for row in rows[:25]), '/ 25 grid settings certify all three wrong-region exclusions at target.')
    print('Remaining grid point has a middle-read affine upper bound of', middle_upper,
          'parts per billion of nominal pressure.')


if __name__ == '__main__':
    main()
