"""Certify the unequal-blockage phase diagram and check the original footprint LP."""
import argparse
import csv
from fractions import Fraction as F
from io import BytesIO, StringIO
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linprog

from regional_parallel_switch import COLUMNS
from regional_read_regret import CLASSES, grid_feasible, pressure


HERE = Path(__file__).resolve().parent
BETA = F(1, 2)
TOLERANCE = F(3261, 5_000_000)
PRESSURE_CAP = F(3, 2)
FOOTPRINTS = tuple(tuple(int(col in (i, i + 1)) for col in COLUMNS)
                   for i in range(-1, max(COLUMNS) + 1))


def footprint_ratios(ratio, cross_ratio):
    return tuple(ratio if mask[-1] else cross_ratio if mask[2] and mask[3] else 1
                 for mask in FOOTPRINTS)


def original_pressure(state, ratio, cross_ratio=1):
    conductance = [
        sum(mass * (1 - BETA * weight * marked)
            for mass, marked in zip(state, mask, strict=True))
        for mask, weight in zip(FOOTPRINTS, footprint_ratios(ratio, cross_ratio), strict=True)
    ]
    return 1 / min(conductance)

def parameters(q, ratio):
    r = 1 - q
    plateau = ratio / (1 + 2 * ratio)
    return plateau, q - plateau, r - plateau / ratio, ratio * r


def optimal_policy(q, ratio, read, t):
    """Return the attaining state and minimum weighted hit at an exact reply."""
    r = 1 - q
    p, z, w, saturation = parameters(q, ratio)
    if saturation <= q / 2:
        a, c = (t, q - t) if read == 0 else (q - t, t)
        return (a, F(0), c, F(0), r), max(t, q - t)
    if read == 0:
        c = min(z, q - t)
        return (t, q - t - c, c, w, r - w), max(t, q - t, p)
    x = max(0, (saturation - t) / (1 + ratio))
    peak = max(q - t, t + x)
    return (q - t, F(0), t, x, r - x), peak


def witness_bounds(q, ratio):
    p, z, w, saturation = parameters(q, ratio)
    if saturation <= q / 2:
        return F(0), F(0)

    slope = ratio / (1 + ratio)
    local_hit_loss = slope * (p - z) * z / (z + slope * p)
    local_pressure = pressure(p + local_hit_loss, BETA) - pressure(p, BETA)
    remote_pressure = F(0)
    if saturation < q:
        weight = (q - saturation) / p
        remote_hit_loss = ratio * weight * w / (ratio + weight)
        remote_pressure = pressure(p + remote_hit_loss, BETA) - pressure(p, BETA)
    return local_pressure, remote_pressure


def independent_optima(q, ratio, read, replies, cross_ratio=1):
    """Build HiGHS rows from the incidence of each original geometric footprint."""
    masks = np.array(FOOTPRINTS, dtype=float)
    masks *= np.array(footprint_ratios(ratio, cross_ratio), dtype=float)[:, None]
    first = next(index for index in range(3) if index != read)
    second = next(index for index in range(3) if index not in (read, first))
    base = replies[:, None] * masks[:, read] + (q - replies[:, None]) * masks[:, second]
    base += (1 - q) * masks[:, 4]
    local = masks[:, first] - masks[:, second]
    remote = masks[:, 3] - masks[:, 4]
    inequalities = np.column_stack((local, remote, -np.ones(len(masks))))
    peaks = []
    for t, offset in zip(replies, base, strict=True):
        result = linprog([0, 0, 1], A_ub=inequalities, b_ub=-offset,
                         bounds=[(0, q - t), (0, 1 - q), (0, None)], method="highs")
        assert result.success, result.message
        peaks.append(result.fun)
    return base, local, remote, np.array(peaks)


def check_case(q, gamma):
    ratio = gamma / BETA
    r = 1 - q
    p, z, _, saturation = parameters(q, ratio)
    losses = witness_bounds(q, ratio)
    knots = sorted({F(0), q} | {t for t in (z, p, saturation) if 0 < t < q})
    replies = set(knots) | {q * i / 32 for i in range(33)}
    replies |= {(a + b) / 2 for a, b in zip(knots, knots[1:])}
    replies = sorted(replies)
    lp_replies = np.array(replies, dtype=float)
    exclusions = 0
    for read, loss in zip((0, 2), losses, strict=True):
        peaks = []
        for t in replies:
            state, peak = optimal_policy(q, ratio, read, t)
            assert min(state) >= 0 and state[read] == t
            assert sum(state[:3]) == q and sum(state) == 1
            assert original_pressure(state, ratio) == pressure(peak, BETA)
            peaks.append(peak)
        data = independent_optima(float(q), float(ratio), read, lp_replies)
        np.testing.assert_allclose(data[-1], np.array(peaks, dtype=float), rtol=0, atol=2e-9)
        required_region = 0 if read == 0 else 1
        for affine in CLASSES.values():
            forbidden = loss and affine[required_region]
            tested_loss = float(loss / 2) if forbidden else 3e-9
            feasible = grid_feasible(float(q), float(BETA), tested_loss, lp_replies, data, affine)
            assert feasible == (not forbidden), (q, gamma, read, affine, loss)
            exclusions += int(bool(forbidden))

    if saturation <= (1 - 1 / PRESSURE_CAP) / BETA:
        check_acceptance(q, ratio)
    return losses, 2 * len(replies), exclusions


def check_acceptance(q, ratio):
    """Check the exact read thresholds using corner states and an attainable pass."""
    r = 1 - q
    hit_cap = (1 - 1 / PRESSURE_CAP) / BETA
    threshold_a, threshold_c = 1 - hit_cap, hit_cap - r
    assert q < hit_cap and ratio * r <= hit_cap
    for read, threshold in ((0, threshold_a), (2, threshold_c)):
        for t in (F(0), threshold / 2, threshold, (threshold + q) / 2, q):
            states = []
            for b in (F(0), q - t):
                a, c = (t, q - t - b) if read == 0 else (q - t - b, t)
                for x in (F(0), r):
                    states.append((a, b, c, x, r - x))
            worst = max(original_pressure(state, ratio) for state in states)
            assert (worst > PRESSURE_CAP) == (t < threshold if read == 0 else t > threshold)
            assert min(original_pressure(state, ratio) for state in states) <= PRESSURE_CAP
    if q == F(3, 5):
        assert 1 - (1 - threshold_a / q) ** 2 == F(65, 81)
        assert (1 - threshold_c / q) ** 2 == F(25, 81)


def interval_bound(q, lower, upper):
    """Exact lower bound on the smaller loss throughout a strength interval."""
    r = 1 - q
    left, right = lower / BETA, upper / BETA
    p0, z0, w0, _ = parameters(q, left)
    p1, z1, _, _ = parameters(q, right)
    s0, s1 = left / (1 + left), right / (1 + right)
    v0, v1 = (q - right * r) / p1, (q - left * r) / p0
    local = s0 * (p0 - z0) * z1 / (z0 + s1 * p1)
    remote = left * v0 * w0 / (right + v1)
    return pressure(p0 + min(local, remote), BETA) - pressure(p0, BETA)


def paper_figure(q):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.28, 2.08), layout="constrained")
    strengths = [F(i, 1000) for i in range(300, 826)]
    losses = np.array([witness_bounds(q, gamma / BETA) for gamma in strengths], dtype=float)
    left, right = BETA * q / (2 * (1 - q)), BETA * q / (1 - q)
    ax.axvspan(float(left), float(right), color="#e8eef6")
    ax.plot(strengths, 100 * losses[:, 0], color="#205890", lw=1.6, label="Read 0, local affine")
    ax.plot(strengths, 100 * losses[:, 1], color="#b34c35", lw=1.6, ls="--", label="Read 2, remote affine")
    ax.axhline(100 * float(TOLERANCE), color="#424242", lw=.8, ls=":", label="Fixed tolerance")
    ax.set(xlabel=r"Isolated blockage strength $\gamma$", ylabel="Pressure loss bound (%)",
           xlim=(.3, .825), ylim=(0, None), xticks=(.3, .375, .5, .625, .75, .825))
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.legend(loc="upper left", fontsize=6.5, frameon=False)
    data = BytesIO()
    fig.savefig(data, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return data.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    verify = parser.parse_args().verify
    start = process_time()
    records = []
    total_replies = total_exclusions = 0
    for q in (F(3, 5), F(51, 100), F(33, 50)):
        upper = BETA * q / (1 - q)
        sweep = {F(i, 20) for i in range(1, 20)}
        for boundary in (upper / 2, upper):
            sweep |= {boundary + F(i, 200) for i in (-1, 0, 1)}
        for gamma in sorted(sweep):
            assert process_time() - start < 120, "CPU budget exhausted"
            (local, remote), replies, exclusions = check_case(q, gamma)
            total_replies += replies
            total_exclusions += exclusions
            records.append((str(q), str(gamma), f"{float(local):.12g}", f"{float(remote):.12g}",
                            str(bool(local and remote)), str(min(local, remote) > TOLERANCE),
                            replies, exclusions))

    q = F(3, 5)
    lower, upper = F(38, 100), F(745, 1000)
    endpoints = [lower + F(i, 100_000) for i in range(int((upper - lower) * 100_000) + 1)]
    certified = min(interval_bound(q, a, b) for a, b in zip(endpoints, endpoints[1:]))
    assert endpoints[-1] == upper and certified > TOLERANCE, float(certified)

    archive = StringIO()
    writer = csv.writer(archive, lineterminator="\n")
    writer.writerow(("local_mass", "isolated_strength", "wrong_region_read0_lower",
                     "wrong_region_read2_lower", "strict_switch", "certified_at_fixed_tolerance",
                     "independent_reply_lps", "independent_exclusions"))
    writer.writerows(records)
    for name, data in (("regional-unequal-blockage.csv", archive.getvalue().encode()),
                       ("regional-unequal-blockage.pdf", paper_figure(q))):
        path = HERE / name
        if verify:
            assert path.read_bytes() == data, name
        else:
            path.write_bytes(data)
    cpu = process_time() - start
    assert cpu < 120
    print(f"{len(records)} settings, {total_replies} reply LPs, {len(records) * 8} policy-class LPs "
          f"({total_exclusions} independently infeasible).")
    print(f"Uniform lower bound on [{float(lower)}, {float(upper)}]: "
          f"{100 * float(certified):.9f}% nominal pressure.")
    print(f"CPU seconds: {cpu:.3f}")


if __name__ == "__main__":
    main()
