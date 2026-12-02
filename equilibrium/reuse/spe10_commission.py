"""Choose a single pressure-qualification layout for a family of outlet settings."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
from hashlib import sha256

import numpy as np

from saigup_inlet import ROOT, fixed_flux, fixed_head, service
from saigup_layout_transfer import (
    SINGLE,
    DOUBLE,
    FREE,
    PRIMARY,
    LocalScore,
    flow,
    optimize_path,
    test_placement,
    write_rows,
)
from saigup_layout_transfer import timed_service
from saigup_meter_error import PairEnvelope, bounds, decisions, worst_report
from spe10 import ASCII, DIGEST

M = 24
PLATES = ((7, 48, 7), (24, 112, 30), (41, 48, 7), (60, 112, 30), (74, 48, 7), (83, 112, 30))
TRAIN = sorted(
    {tuple(sorted((x + k) % 8 for x in base)) for base in ((0, 1, 2), (0, 1, 3), (0, 2, 4)) for k in range(8)}
)
TEST = sorted(set(combinations(range(8), 3)) - set(TRAIN))
SEGMENTS = (range(0, 8), range(8, 16), range(16, 23))
assert len(TRAIN) == 24 and len(TEST) == 32


def fields(archive):
    assert sha256(archive.read_bytes()).hexdigest() == DIGEST
    with ZipFile(archive) as z:
        body = z.read("spe_perm.dat")
        assert sha256(body).hexdigest() == ASCII
        return np.fromstring(body, sep=" ").reshape(3, 85, 220, 60)


def network(raw, plate, banks):
    k, y, x = plate
    kx, ky = raw[:2, k, y : y + 16, x : x + M]
    assert np.all(np.isfinite([kx, ky])) and min(kx.min(), ky.min()) > 0
    gx = 1 / (1 / kx[:, :-1] + 1 / kx[:, 1:])
    gy = 4 / (1 / ky[:-1] + 1 / ky[1:])
    return assemble_plate(gx, gy, banks)


def assemble_plate(gx, gy, banks):
    cells = np.arange(16 * M).reshape(16, M)
    interior = np.r_[gx.ravel(), gy.ravel()]
    r = np.median(1 / interior)
    outlets = cells[-1, [3 * g + j for g in banks for j in range(3)]]
    src = cells.size
    a = np.r_[np.full(M, src), cells[:, :-1].ravel(), cells[:-1].ravel(), outlets]
    b = np.r_[cells[0], cells[:, 1:].ravel(), cells[1:].ravel(), np.full(len(outlets), src + 1)]
    g = np.r_[np.full(M, 1 / r), interior, np.full(len(outlets), 1 / r)]
    return a, b, g, src, M, r


def table(score, targets, *, include_four=True):
    """Only targets in the survey contribute. Each requires at most four ports."""
    terms = np.zeros((M, 3, 3), dtype=int)
    for j in targets:
        _, internal = score.block(j, DOUBLE)
        terms[j, :, DOUBLE] += internal
        i = j + 1
        for prev in (FREE, SINGLE, DOUBLE):
            if i < max(1, prev):
                continue
            p, _ = score.block(i - max(1, prev), prev)
            for kind in (FREE, SINGLE, DOUBLE):
                if i + max(1, kind) > M:
                    continue
                if not include_four and prev == DOUBLE and kind == DOUBLE:
                    continue
                q, _ = score.block(i, kind)
                terms[i, prev, kind] += score.decided(p[0] + q[0], p[1] + q[1])
    return terms


def choose(terms, count, kinds):
    options = []
    for budget in range(9):
        reward, ndirect, groups = optimize_path(M, budget, kinds, lambda i, p, k: int(terms[i, p, k]))
        options.append((2 * count * budget - 3 * reward, budget, -ndirect, groups))
    return min(options)[-1]


def inputs_for(targets):
    return sorted({i for j in targets for i in range(max(0, j - 1), min(M, j + 3))})


def commission(archive, out):
    test_placement()
    raw = fields(archive)
    rng = np.random.default_rng(731)
    plans, samples, timings = [], [], []
    for plate in PLATES:
        begin = perf_counter()
        assignments = rng.permutation(np.repeat(np.arange(3), 8))
        shares, ratios = [], []
        dense = np.zeros((M, 3, 3), dtype=int)
        survey = np.zeros_like(dense)
        nread = 0
        for banks, segment in zip(TRAIN, assignments, strict=True):
            net = network(raw, plate, banks)
            p, q = flow(net)
            shares.append(q)
            ratios.append(p / net[-1])
            score = LocalScore(q, ratios[-1], PRIMARY)
            whole = table(score, range(M - 1))
            parts = [table(score, seg) for seg in SEGMENTS]
            assert np.array_equal(sum(parts), whole)
            dense += whole
            targets = SEGMENTS[segment]
            ports = inputs_for(targets)
            sparse = np.full(M, np.nan)
            sparse[ports] = q[ports]
            observed = table(LocalScore(sparse, ratios[-1], PRIMARY), targets)
            assert np.array_equal(observed, parts[segment])
            survey += 3 * observed
            nread += len(ports)
            samples.append(
                (plate[0], "-".join(map(str, banks)), segment, len(ports), p, " ".join(map(str, ports)))
            )
        avg = LocalScore(np.mean(shares, axis=0), np.mean(ratios), PRIMARY)
        mean_terms = table(avg, range(M - 1))

        def measured(groups, n):
            return {"meters": groups, "commission_reports": n}

        full_reports = len(TRAIN) * (M + 1)
        layouts = {
            "dense": measured(choose(dense, len(TRAIN), (SINGLE, DOUBLE)), full_reports),
            "mean": measured(choose(mean_terms, 1, (SINGLE, DOUBLE)), full_reports),
            "sparse": measured(choose(survey, len(TRAIN), (SINGLE, DOUBLE)), nread + len(TRAIN)),
            "dense-direct": measured(choose(dense, len(TRAIN), (SINGLE,)), full_reports),
            "zero": measured([], 0),
        }
        for b in (4, 8):
            layouts[f"center{b}"] = measured([[i] for i in range((M - b) // 2, (M - b) // 2 + b)], 0)
        # Independently check that the aggregated rewards equal the original per-profile counts.
        for config in layouts.values():
            groups = config["meters"]
            replay = sum(LocalScore(q, r, PRIMARY).count(groups) for q, r in zip(shares, ratios, strict=True))
            occupancy = {g[0]: len(g) for g in groups}
            pos, prev, total = 0, FREE, 0
            while pos < M:
                kind = occupancy.get(pos, FREE)
                total += dense[pos, prev, kind]
                pos += max(1, kind)
                prev = kind
            assert replay == total
        plans.append({"plate": plate, "rules": layouts})
        timings.append((plate[0], perf_counter() - begin))
    (out / "spe10-commission-lock.json").write_text(json.dumps(plans, sort_keys=True, indent=1) + "\n")
    write_rows(out / "spe10-commission-survey.csv", "layer banks segment port_count pressure ports", samples)
    write_rows(out / "spe10-commission-setup.csv", "layer suite_s", timings)


def grade(archive, lock, out):
    begin = perf_counter()
    raw = fields(archive)
    decode = perf_counter() - begin
    records = json.loads(lock.read_text())
    assert [tuple(v["plate"]) for v in records] == list(PLATES)
    summary, details, timing = [], [], []
    for record in records:
        plate = record["plate"]
        for banks in TEST:
            begin = perf_counter()
            net = network(raw, plate, banks)
            geometry = perf_counter() - begin
            a, b, g, src, m, r = net
            nominal, q = flow(net)
            independent = fixed_head(a, b, g, src)
            cap = nominal + 2 * r / m**2
            refcap = independent + 2 * r / m**2
            np.testing.assert_allclose(nominal, independent, rtol=2e-8, atol=0)
            pressure = []
            for j in range(m - 1):
                change = g.copy()
                change[j : j + 2] *= 0.5
                head, _ = fixed_flux(a, b, change, src)
                reference = fixed_head(a, b, change, src)
                np.testing.assert_allclose(reference, head[src], rtol=2e-8, atol=0)
                assert (reference <= refcap) == (head[src] <= cap)
                pressure.append(reference)
            labels = np.where(np.array(pressure) <= refcap, 1, -1)
            _, actual, _, centered, final, _, _, elapsed = service(net, "full", 0.0, False, 1.0, 2)
            np.testing.assert_allclose(actual, pressure, rtol=2e-8, atol=0)
            assert np.array_equal(final, labels)
            bank_id = "-".join(map(str, banks))
            timing.append(
                (plate[0], bank_id, "full", decode, geometry, elapsed, np.count_nonzero(centered == 0))
            )
            for name, rule in record["rules"].items():
                groups = rule["meters"]
                z = np.array([sum(q[g]) for g in groups])
                envelope = PairEnvelope(m, groups)
                sturdy, hit, signs = worst_report(z, envelope, (nominal, r, cap), "relative", PRIMARY)
                adverse = decisions(
                    envelope, *bounds(z * (1 + PRIMARY * signs), PRIMARY, "relative", False), nominal, r, cap
                )[0]
                assert np.count_nonzero(adverse) == hit
                for verdict in (adverse, sturdy):
                    assert np.all((verdict == 0) | (verdict == labels))
                scores = LocalScore(q, nominal / r, PRIMARY)
                guaranteed = np.count_nonzero(sturdy)
                assert scores.count(groups) <= guaranteed <= hit
                final, nfallback, elapsed = timed_service(net, groups)
                assert np.array_equal(final, labels)
                summary.append(
                    (
                        plate[0],
                        bank_id,
                        name,
                        len(groups),
                        sum(map(len, groups)),
                        rule["commission_reports"],
                        int((sturdy == 1).sum()),
                        int((sturdy == -1).sum()),
                        int(hit),
                        ",".join(map(str, signs)),
                    )
                )
                for i, (p, truth, robust, observed) in enumerate(
                    zip(pressure, labels, sturdy, adverse, strict=True)
                ):
                    details.append((plate[0], bank_id, i, name, cap, p, truth, robust, observed))
                timing.append((plate[0], bank_id, name, decode, geometry, elapsed, nfallback))
    write_rows(
        out / "spe10-commission-outcomes.csv",
        "layer banks rule reports constituents commissioning pass reject witness_count signs",
        summary,
    )
    write_rows(
        out / "spe10-commission-pressure.csv",
        "layer banks inlet rule cap fixed_head_pressure truth robust adverse",
        details,
    )
    write_rows(
        out / "spe10-commission-service.csv",
        "layer banks rule decode_s geometry_s nominal_screen_and_fallback_s centered_fallbacks",
        timing,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["lock", "grade"])
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--lock-file", type=Path, default=ROOT / "spe10-commission-lock.json")
    args = p.parse_args()
    if args.mode == "lock":
        commission(args.archive, args.output)
    else:
        grade(args.archive, args.lock_file, args.output)
