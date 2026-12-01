"""Classify the two-read switch with independent strengths of two blockages."""
import argparse
import csv
from fractions import Fraction as F
from io import BytesIO, StringIO
from itertools import combinations, product
from time import process_time

import numpy as np

from regional_read_regret import CLASSES, grid_feasible, pressure
from regional_unequal_blockage import (
    BETA, HERE, PRESSURE_CAP, TOLERANCE, independent_optima, original_pressure,
)


def localization(q, mu, lam):
    r = 1 - q
    plateau = lam * r / (1 + lam)
    slope = mu * lam / (mu + lam)
    saturation = lam * r / mu
    assert plateau < q / 2 and 0 < slope < 1
    z = min(q / (1 + mu), (q - slope * r) / (1 + slope))
    local = z < q / 2
    remote = local and z < saturation < q
    return z, slope, saturation, local, remote


def optimal_policy(q, mu, lam, t, read, case):
    r = 1 - q
    z, _, saturation, local, _ = case
    if not local:
        middle = q / 2
        x = max(0, min(lam * r / (1 + lam), (lam * r - mu * middle) / (mu + lam)))
        a, c = (t, q - t) if read == 0 else (q - t, t)
        return (a, F(0), c, x, r - x), max(t, q - t)
    if read == 0:
        c = min(z, q - t)
        x = max(0, (lam * r - mu * z) / (mu + lam))
        peak = max(t, q - t, q - z)
        return (t, q - t - c, c, x, r - x), peak
    x = F(0) if saturation <= z else max(0, (lam * r - mu * t) / (mu + lam))
    peak = max(q - t, t, x, mu * (t + x), lam * (r - x))
    return (q - t, F(0), t, x, r - x), peak


def witness_losses(q, mu, lam, case):
    z, slope, saturation, local, remote = case
    p = q - z
    remote_witness = z
    local_hit = remote_hit = F(0)
    if local:
        tangent = mu if saturation <= z else slope
        local_hit = tangent * (p - z) * z / (z + tangent * p)
    if remote:
        remote_witness = min(saturation, slope * (1 - q) / (1 - slope))
        assert z < remote_witness < q
        x0 = (lam * (1 - q) - mu * z) / (mu + lam)
        x1 = (lam * (1 - q) - mu * remote_witness) / (mu + lam)
        weight = (q - remote_witness) / p
        remote_hit = (weight * x0 - x1) / (weight / lam + 1 / mu)
        assert remote_hit > 0
    baseline = pressure(p, BETA)
    return (pressure(p + local_hit, BETA) - baseline,
            pressure(p + remote_hit, BETA) - baseline, remote_witness)


def acceptance(q, mu, lam):
    """Return the ambiguity cutoffs and masses at the fixed pressure cap."""
    hit_cap = (1 - 1 / PRESSURE_CAP) / BETA
    r = 1 - q
    x_minimum = max(0, r - hit_cap / lam)
    available = hit_cap / mu
    assert hit_cap > q and x_minimum <= available
    a_pass = 1 - available if x_minimum == 0 else 2 * q
    c_pass = available - r if x_minimum == 0 else -q
    c_fail = available - x_minimum

    def cdf(t):
        t = max(0, min(t, q))
        return 1 - (1 - t / q) ** 2

    return (a_pass, c_pass, c_fail, cdf(a_pass), cdf(c_fail) - cdf(c_pass))


def exact_acceptance_check(q, mu, lam, a_pass, c_pass, c_fail):
    r = 1 - q
    hit_cap = (1 - 1 / PRESSURE_CAP) / BETA
    x_minimum = max(0, r - hit_cap / lam)
    # Probe cutoffs, sides of cutoffs, and equalities against full-mask pressures.
    knots = sorted({F(0), q} | {t for t in (a_pass, c_pass, c_fail) if 0 < t < q})
    for t in set(knots) | {(l + u) / 2 for l, u in zip(knots, knots[1:])}:
        for read, can_pass, must_pass in ((0, True, t >= a_pass), (2, t <= c_fail, t <= c_pass)):
            states = []
            for b in (F(0), q - t):
                a, c = (t, q - t - b) if read == 0 else (q - t - b, t)
                for x in (F(0), r):
                    states.append((a, b, c, x, r - x))
            worst = max(original_pressure(state, lam, mu) for state in states)
            assert (worst <= PRESSURE_CAP) == must_pass
            a, c = (t, F(0)) if read == 0 else (q - t, t)
            witness = (a, q - a - c, c, x_minimum, r - x_minimum)
            assert (original_pressure(witness, lam, mu) <= PRESSURE_CAP) == can_pass


def check_case(q, alpha, gamma):
    mu, lam = alpha / BETA, gamma / BETA
    case = localization(q, mu, lam)
    z, slope, saturation, local, remote = case
    loss_a, loss_c, remote_witness = witness_losses(q, mu, lam, case)
    replies = {q * i / 16 for i in range(17)}
    candidates = (z, q - z, saturation, remote_witness)
    # Intersections of affine possible optimum pieces for read c.
    r = 1 - q
    pieces = ((q, -1), (0, 1), (0, mu), (slope * r, slope), (lam * r / (1 + lam), 0))
    candidates += tuple((v - u) / (m - n) for (u, m), (v, n) in combinations(pieces, 2) if m != n)
    replies = sorted(replies | {t for t in candidates if 0 < t < q})
    numeric_replies = np.array(replies, dtype=float)
    exclusions = 0
    for read, bound in ((0, loss_a), (2, loss_c)):
        expected = []
        for t in replies:
            state, peak = optimal_policy(q, mu, lam, t, read, case)
            assert min(state) >= 0 and sum(state[:3]) == q and sum(state) == 1 and state[read] == t
            assert original_pressure(state, lam, mu) == pressure(peak, BETA)
            expected.append(peak)
        data = independent_optima(float(q), float(lam), read, numeric_replies, float(mu))
        np.testing.assert_allclose(data[-1], np.array(expected, dtype=float), atol=2e-9, rtol=0)
        for affine in CLASSES.values():
            excluded = bool(bound and affine[0 if read == 0 else 1])
            tested_loss = float(bound / 2) if excluded else 3e-9
            feasible = grid_feasible(float(q), float(BETA), tested_loss, numeric_replies, data, affine)
            assert feasible != excluded, (q, alpha, gamma, read, affine, bound)
            exclusions += int(excluded)

    a_pass, c_pass, c_fail, ambiguous_a, ambiguous_c = acceptance(q, mu, lam)
    assert ambiguous_c <= ambiguous_a and (a_pass > q or a_pass + c_pass == q)
    exact_acceptance_check(q, mu, lam, a_pass, c_pass, c_fail)
    return (local, remote, loss_a, loss_c, ambiguous_a, ambiguous_c, 2 * len(replies), exclusions)


def panel(q, strengths):
    r = 1 - q
    threshold = q / (2 - q)
    points = set(product(strengths, repeat=2))
    for alpha in strengths:
        mu = alpha / BETA
        boundaries = [q * mu / (r * (mu + 1)), q * mu / r]
        if mu > threshold:
            boundaries.append(threshold * mu / (mu - threshold))
        for lam in boundaries:
            if 0 < BETA * lam < 1:
                points.add((alpha, BETA * lam))
    return sorted(points)


def paper_figure(q):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    strength = np.linspace(0.001, .999, 500)
    gamma, alpha = np.meshgrid(strength, strength, indexing="ij")
    mu, lam = alpha / float(BETA), gamma / float(BETA)
    r = 1 - float(q)
    slope = mu * lam / (mu + lam)
    local = (mu > 1) | (slope > float(q / (2 - q)))
    saturation = lam * r / mu
    remote = local & (lam * r + saturation > float(q)) & (saturation < float(q))
    category = local.astype(int) + remote.astype(int)
    colors = ("#e8ebed", "#efc99c", "#397aa3")
    fig, ax = plt.subplots(figsize=(3.25, 2.70), layout="constrained")
    ax.pcolormesh(strength, strength, category, shading="nearest",
                  cmap=ListedColormap(colors), norm=BoundaryNorm((-.5, .5, 1.5, 2.5), 3),
                  rasterized=True)
    ax.plot([.5, .5], [.375, .75], color="#151515", lw=1, ls=":")
    handles = [Patch(facecolor=c, label=label) for c, label in zip(
        colors, ("Both reads affine", "Only read 0 requires nonlinearity", "Reads require different regions"),
        strict=True,
    )]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1),
              frameon=False, fontsize=6.5, ncol=1, borderaxespad=0.3)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"Cross-region weakening $\alpha$",
           ylabel=r"Isolated weakening $\gamma$")
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    data = BytesIO()
    fig.savefig(data, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return data.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare regenerated CSV and figure with archive")
    args = parser.parse_args()
    start = process_time()
    archive = StringIO()
    writer = csv.writer(archive, lineterminator="\n")
    writer.writerow(("local_mass", "cross_strength", "isolated_strength", "read0_needs_local",
                     "read2_needs_remote", "read0_loss_lower", "read2_loss_lower",
                     "read0_fallback", "read2_fallback", "reply_lps", "policy_lp_exclusions", "main_grid"))
    main_strengths = tuple(F(i, 20) for i in range(1, 20))
    stress = tuple(F(i, 10) for i in (1, 3, 5, 7, 9))
    main_q = F(3, 5)
    total = reply_lps = exclusions = switches = fixed_tol = no_gap = 0
    switch_gaps = []
    for q, strengths in ((main_q, main_strengths), (F(4, 7), stress), (F(13, 20), stress)):
        for alpha, gamma in panel(q, strengths):
            assert process_time() - start < 120, "CPU budget exhausted"
            local, remote, loss_a, loss_c, a, c, count, excluded = check_case(q, alpha, gamma)
            total += 1
            reply_lps += count
            exclusions += excluded
            main_grid = q == main_q and alpha in strengths and gamma in strengths
            if main_grid:
                switches += int(remote)
                fixed_tol += int(min(loss_a, loss_c) > TOLERANCE)
                no_gap += int(a == c)
                if remote:
                    switch_gaps.append(a - c)
            writer.writerow((q, alpha, gamma, local, remote, f"{float(loss_a):.12g}", f"{float(loss_c):.12g}",
                             str(a), str(c), count, excluded, main_grid))
    for name, data in (("regional-independent-blockage.csv", archive.getvalue().encode()),
                       ("regional-independent-blockage.pdf", paper_figure(main_q))):
        path = HERE / name
        if args.verify:
            assert path.read_bytes() == data, name
        else:
            path.write_bytes(data)

    elapsed = process_time() - start
    assert elapsed < 120
    print(f"{total} settings, {reply_lps} reply LPs, {8 * total} policy LPs ({exclusions} exclusions).")
    print(f"Main grid: {switches} switches, {fixed_tol} certified at fixed tolerance, {no_gap} tied verdict rates.")
    print(f"Within strict switches, 100 x fallback gap ranges "
          f"from {float(100 * min(switch_gaps)):.8f} to {float(100 * max(switch_gaps)):.8f}.")
    print(f"CPU seconds: {elapsed:.3f}")


if __name__ == "__main__":
    main()
