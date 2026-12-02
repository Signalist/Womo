"""Frozen single-phase inlet throttle experiment on a corner-point slice graph."""

import argparse
import csv
import hashlib
from pathlib import Path
import tarfile
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

DIGEST = "6a23a04b3e6d7db6fc628317a33a4f4bb12471a775ea79fb8e1fa7d01e65943c"
ROOT = Path(__file__).resolve().parent
METHODS = ("zero", "concentrated", "dispersed", "direct4", "direct8", "full")
SCENARIOS = ((0.0, False), (1 / 6400, False), (1 / 6400, True))


def read_source(path, layer=10):
    if not 0 <= layer < 20:
        raise ValueError("SAIGUP layer must be between 0 and 19")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    with tarfile.open(path) as archive:

        def array(name, shape):
            block = archive.extractfile(name).read().decode().split(None, 1)[1].split("/")[0]
            return np.fromstring(block, sep=" ").reshape(shape)

        coord = array("SAIGUP.COORD", (121, 41, 2, 3))
        assert np.array_equal(coord[:, :, 0, :2], coord[:, :, 1, :2])
        xy = coord[:, :, 0, :2]
        assert (np.diff(xy, axis=0) == (0, 75)).all()
        assert (np.diff(xy, axis=1) == (75, 0)).all()
        props = {
            k: array("028." + k, (20, 120, 40))[layer] for k in ("PERMX", "PERMY", "MULTX", "MULTY", "NTG")
        }
        props["active"] = array("SAIGUP.ACTNUM", (20, 120, 40))[layer].astype(bool)
        # layer, top/bottom, row, south/north, column, west/east
        corners = array("SAIGUP_A1.ZCORN", (20, 2, 120, 2, 40, 2))[layer]
        return props, corners


def strip(props, corners, start):
    active = props["active"][start : start + 16]
    ids = np.arange(active.size).reshape(active.shape)
    left, right, conductance = [], [], []
    for axis, name in ((0, "Y"), (1, "X")):
        k = (props["PERM" + name] * props["NTG"])[start : start + 16]
        mult = props["MULT" + name][start : start + 16]
        low = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        high = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        z = corners[:, start : start + 16]
        if axis == 0:
            za, zb = z[:, :-1, 1], z[:, 1:, 0]
        else:
            za = z[:, :, :, :-1, 1].transpose(0, 1, 3, 2)
            zb = z[:, :, :, 1:, 0].transpose(0, 1, 3, 2)
        overlap = np.maximum(0, np.minimum(za[1], zb[1]) - np.maximum(za[0], zb[0])).mean(axis=-1)
        take = active[low] & active[high] & (k[low] > 0) & (k[high] > 0) & (mult[low] > 0) & (overlap > 0)
        left.extend(ids[low][take])
        right.extend(ids[high][take])
        # Face length and center spacing are both 75 m.
        conductance.extend(2 * overlap[take] * mult[low][take] / (1 / k[low][take] + 1 / k[high][take]))
    a, b, g = map(np.asarray, (left, right, conductance))
    graph = coo_matrix((g, (a, b)), shape=(active.size, active.size))
    _, labels = connected_components(graph, directed=False)
    spanning = np.intersect1d(labels[ids[0, active[0]]], labels[ids[-1, active[-1]]])
    keep = np.isin(labels, spanning)
    interior = keep[a] & keep[b]
    index = keep.cumsum() - 1
    a, b, g = index[a[interior]], index[b[interior]], g[interior]
    inlet, outlet = [index[row[keep[row]]] for row in (ids[0], ids[-1])]
    if len(inlet) < 8 or not len(outlet):
        raise ValueError(f"strip {start} fails through-connectivity gate: {len(inlet)} inlets")
    r = np.median(1 / g)
    source, sink = int(keep.sum()), int(keep.sum()) + 1
    a = np.r_[np.full(len(inlet), source), a, outlet]
    b = np.r_[inlet, b, np.full(len(outlet), sink)]
    g = np.r_[np.full(len(inlet), 1 / r), g, np.full(len(outlet), 1 / r)]
    return a, b, g, source, len(inlet), r


def fixed_flux(a, b, g, source):
    n = source + 2
    lap = coo_matrix((np.r_[g, g, -g, -g], (np.r_[a, b, a, b], np.r_[a, b, b, a])), shape=(n, n)).tocsc()
    solver = splu(lap[:-1, :-1].tocsc())
    force = np.zeros(n - 1)
    force[source] = 1
    head = solver.solve(force)
    return head, solver


def fixed_head(a, b, g, source):
    edge = np.arange(len(a))
    design = coo_matrix(
        (np.r_[np.ones(len(a)), -np.ones(len(a))], (np.r_[edge, edge], np.r_[a, b])),
        shape=(len(a), source + 2),
    ).tocsr()
    cells = design[:, :source]
    boundary = design[:, source].toarray().ravel()
    weight = diags(g)
    head = splu((cells.T @ weight @ cells).tocsc()).solve(-cells.T @ (g * boundary))
    drop = cells @ head + boundary
    current = np.dot(boundary, g * drop)
    np.testing.assert_allclose(current, np.dot(g, drop**2), rtol=2e-8)
    return 1 / current


def layouts(m):
    bases = np.arange(4) * m // 4
    pairs = [(i, i + 1) for i in bases]
    return {
        "zero": [],
        "concentrated": [(i, i + 1) for i in range(0, 8, 2)],
        "dispersed": pairs,
        "direct4": [(i,) for i in bases],
        "direct8": [(p,) for pair in pairs for p in pair],
    }


def intervals(m, groups, readings, error):
    used = [j for group in groups for j in group]
    assert len(set(used)) == len(used)
    remainder = tuple(sorted(set(range(m)) - set(used)))
    blocks = groups + ([remainder] if remainder else [])
    lo = np.maximum(0.0, np.asarray(readings) - error)
    hi = np.minimum(1.0, np.asarray(readings) + error)
    if remainder:
        lo, hi = np.r_[lo, 0.0], np.r_[hi, 1.0]
    low, high = np.zeros(m), np.ones(m)
    for k, group in enumerate(blocks):
        high[list(group)] = min(hi[k], 1 - (lo.sum() - lo[k]))
        if len(group) == 1:
            low[group[0]] = max(lo[k], 1 - (hi.sum() - hi[k]))
    return np.clip(low, 0, 1), np.clip(high, 0, 1)


def interval_test():
    q = np.arange(1, 15, dtype=float)
    q /= q.sum()
    for groups in layouts(len(q)).values():
        rows = np.array([[int(i in group) for i in range(len(q))] for group in groups]).reshape(-1, len(q))
        y = rows @ q
        low, high = intervals(len(q), groups, y, 0.001)
        for i, objective in enumerate(np.eye(len(q))):
            for sign, expected in ((1, low[i]), (-1, high[i])):
                result = linprog(
                    sign * objective,
                    A_ub=np.vstack((rows, -rows)),
                    b_ub=np.r_[y + 0.001, -y + 0.001],
                    A_eq=[np.ones(len(q))],
                    b_eq=[1.0],
                    method="highs",
                )
                assert result.success and abs(sign * result.fun - expected) < 1e-9


def service(network, method, error, alternating, scale, width):
    a, b, g, source, m, r = network
    begin = perf_counter()
    h, factor = fixed_flux(a, b, g, source)
    p0 = h[source]
    q = (p0 - h[b[:m]]) / r
    assert min(q) >= -1e-9 and abs(sum(q) - 1) < 1e-7
    targets = np.arange(m - width + 1)[:, None] + np.arange(width)
    cap = p0 + width * scale * r / m**2
    reads = parts = 0
    if method == "full":
        changes = np.zeros((len(h), m))
        changes[source] = 1
        changes[b[:m], np.arange(m)] = -1
        responses = factor.solve(changes)
        impedance = responses[source, None, :] - responses[b[:m], :]
        # Woodbury correction for the simultaneous changes of the target edges.
        block = impedance[targets[:, :, None], targets[:, None, :]]
        system = 2 * np.eye(width)[None, :, :] - block / r
        currents = q[targets]
        correction = np.linalg.solve(system, currents[..., None])[..., 0]
        lower = upper = p0 + r * np.sum(currents * correction, axis=1)
    else:
        groups = layouts(m)["dispersed" if method == "dispersed_basic" else method]
        reads, parts = len(groups), sum(map(len, groups))
        offsets = error * (-1.0) ** np.arange(reads) if alternating else np.zeros(reads)
        reports = np.array([q[list(group)].sum() for group in groups]) + offsets
        lo, hi = intervals(m, groups, reports, error)
        energy_lo = np.sum(lo[targets] ** 2, axis=1)
        energy_hi = np.sum(hi[targets] ** 2, axis=1)
        if width == 2 and method != "dispersed_basic":
            for group, value in zip(groups, reports, strict=True):
                if len(group) == 2:
                    j = group[0]
                    assert tuple(targets[j]) == group
                    energy_lo[j] = max(energy_lo[j], max(0.0, value - error) ** 2 / 2)
                    energy_hi[j] = min(energy_hi[j], min(1.0, value + error) ** 2)
        lower = p0 / (1 - r * energy_lo / (2 * p0))
        upper = p0 + r * energy_hi
    guard = 2e-9 * p0
    decision = np.where(upper < cap - guard, 1, np.where(lower > cap + guard, -1, 0))
    final = decision.copy()
    for j in np.flatnonzero(decision == 0):
        changed = g.copy()
        changed[targets[j]] *= 0.5
        final[j] = 1 if fixed_flux(a, b, changed, source)[0][source] <= cap else -1
    seconds = perf_counter() - begin
    return cap, lower, upper, decision, final, reads, parts, seconds


def run(path, width):
    interval_test()
    begin = perf_counter()
    data = read_source(path)
    decode_time = perf_counter() - begin
    rows, timing = [], []
    for start in (0, 30, 60, 90):
        begin = perf_counter()
        network = strip(*data, start)
        geometry_time = perf_counter() - begin
        a, b, g, source, m, r = network
        p0 = fixed_head(a, b, g, source)
        truth = []
        for j in range(m - width + 1):
            changed = g.copy()
            changed[j : j + width] *= 0.5
            p = fixed_head(a, b, changed, source)
            np.testing.assert_allclose(fixed_flux(a, b, changed, source)[0][source], p, rtol=2e-8, atol=0)
            truth.append(p)
        truth = np.array(truth)
        scenarios = SCENARIOS if width == 1 else ((1 / 6400, False),)
        methods = METHODS if width == 1 else (*METHODS, "dispersed_basic")
        for error, alternating in scenarios:
            for scale in (0.25, 1, 4):
                for method in methods:
                    cap, low, high, initial, final, reads, parts, elapsed = service(
                        network, method, error, alternating, scale, width
                    )
                    np.testing.assert_allclose(cap, p0 + width * scale * r / m**2, rtol=2e-8, atol=0)
                    assert (low <= truth + 2e-8 * p0).all() and (high >= truth - 2e-8 * p0).all()
                    if method == "full":
                        np.testing.assert_allclose(low, truth, rtol=2e-8, atol=0)
                    assert np.array_equal(final, np.where(truth <= p0 + width * scale * r / m**2, 1, -1))
                    for j in range(len(truth)):
                        rows.append(
                            (
                                start,
                                j,
                                m,
                                scale,
                                error,
                                int(alternating),
                                method,
                                cap,
                                truth[j],
                                low[j],
                                high[j],
                                initial[j],
                                final[j],
                            )
                        )
                    timing.append(
                        (
                            start,
                            scale,
                            error,
                            int(alternating),
                            method,
                            reads,
                            parts,
                            sum(initial == 0),
                            decode_time,
                            geometry_time,
                            elapsed,
                        )
                    )
    return rows, timing


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--pairs", action="store_true")
    args = p.parse_args()
    rows, timing = run(args.archive, 2 if args.pairs else 1)
    catalogue = "pair" if args.pairs else "inlet"
    for name, columns, data in (
        (
            "decisions",
            "strip port ports scale error alternating method cap true_pressure low high initial final",
            rows,
        ),
        (
            "timing",
            "strip scale error alternating method channels components fallback archive_s geometry_s service_s",
            timing,
        ),
    ):
        with (args.output / f"saigup-{catalogue}-{name}.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(columns.split())
            writer.writerows(data)
