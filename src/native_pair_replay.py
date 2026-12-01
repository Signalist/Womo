"""Independently reconstruct the locked native-axis score comparison and sharp guard."""

import argparse
import csv
from datetime import datetime
from io import TextIOWrapper
from itertools import combinations, product
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from native_pair import (CHANNELS, LOCK, OUT, archive_subjects, get_source, read_subject,
                         forecast, native_setup, paired_plan)


CYCLES = tuple(product(combinations(range(3), 2), repeat=2))


def independent_subject(archive, item):
    with archive.open(item) as file:
        reader = csv.DictReader(TextIOWrapper(file))
        records = [(datetime.fromisoformat(row["timestamp"]), *map(float, (row[x] for x in CHANNELS)))
                   for row in reader]
    times = np.array([(row[0] - records[0][0]).total_seconds() for row in records])
    values = np.array([row[1:] for row in records])
    if .008 <= np.median(np.diff(times)) <= .012:
        times, values = times[::2], values[::2]
    possible = len(times)//64
    t = times[:64*possible].reshape(possible, 64)
    y = values[:64*possible].reshape(possible, 64, 6)
    ok = np.all(np.abs(np.diff(t, axis=1)-.020) <= .002, axis=1) & np.isfinite(y).all(axis=(1, 2))
    return y[ok], possible


def masked_outcomes(chunks, locked):
    model = locked["model"]
    anchor = chunks[:, 15, :]
    P = np.tile(anchor[:, None, :], (1, 3, 1))
    measured = chunks[:, (19, 23, 27), :]
    feature = np.concatenate([anchor, *[chunks[:, t] - anchor for t in range(8, 15)]], axis=1)
    X = (feature - np.asarray(model["feature_mean"])) / np.asarray(model["feature_std"])
    R = P + (np.asarray(model["intercept"]) + X @ np.asarray(model["slope"])).reshape(-1, 6, 6)[:, :3]
    motions = np.linalg.norm(np.diff(chunks[:, :16], axis=1).reshape(len(chunks), -1), axis=1)/np.sqrt(90)
    actual = ((measured-P)**2 - (measured-R)**2).reshape(len(chunks), -1).mean(axis=1)
    differences = []
    for bin_id, cfg in enumerate(locked["moments"]):
        rows = (motions >= model["motion_split"]) == bool(bin_id)
        Ca = np.asarray(cfg["covariance"])[:18, :18]
        y = measured[rows]
        first, second = P[rows], R[rows]
        predicted = second + np.asarray(cfg["anchor_correction"]).reshape(6, 6)[:3]
        vectors = np.zeros((len(y), 6, 18))
        for index in range(6):
            vectors[:, index, index::6] = (second - first)[:, :, index] / 9
        W = (vectors @ Ca) @ vectors.transpose(0, 2, 1)
        variance = np.diagonal(W, axis1=1, axis2=2)
        roots = np.sqrt(variance.clip(0))
        margins = []
        for sl in (slice(0, 3), slice(3, 6)):
            r = roots[:, sl]
            s = r.sum(axis=1, keepdims=True)
            margins.append(0.99*np.divide(r, s, where=s > 0, out=np.full_like(r, 1/3)) + 1/300)
        p, q = margins
        independent = np.einsum("na,nb->nab", p, q)
        costs = W[:, :3, 3:]/independent
        chosen = independent.copy()
        optimum = np.zeros(len(y))
        for (i, k), (j, l) in CYCLES:
            template = np.zeros((3, 3))
            template[i, j] = template[k, l] = 1
            template[i, l] = template[k, j] = -1
            for sign in (-1, 1):
                change = sign * template
                limits = independent[:, change < 0].min(axis=1)
                scale = np.linalg.norm(change/np.sqrt(independent), axis=(1, 2))
                step = np.minimum(limits, .5/scale)
                gain = -np.sum(costs*change, axis=(1, 2))*step
                better = gain > optimum
                chosen[better] = independent[better] + step[better, None, None]*change
                optimum[better] = gain[better]
        error = np.empty((len(y), 3, 3))
        for i, j in product(range(3), repeat=2):
            reconstructed = predicted.copy()
            reconstructed[:, :, i] += (y[:, :, i] - predicted[:, :, i])/p[:, i, None]
            reconstructed[:, :, j+3] += (y[:, :, j+3] - predicted[:, :, j+3])/q[:, j, None]
            read_gap = ((reconstructed-first)**2 - (reconstructed-second)**2).mean(axis=(1, 2))
            error[:, i, j] = (read_gap-actual[rows])**2
        differences.append((np.sum(chosen*error), np.sum(independent*error)))
    return np.array(differences).sum(axis=0)/len(chunks)


def sharp_checks():
    rng = np.random.default_rng(55827)
    max_sharp_error, max_checkerboard = 0., 0.
    for _ in range(600):
        p, q = rng.dirichlet([2, 2, 2], size=2)
        costs = rng.normal(size=(1, 3, 3))
        independent, paired = paired_plan(p[None], q[None], costs)
        B = ((paired - independent)/np.sqrt(independent))[0]
        left, sv, right_t = np.linalg.svd(B)
        least, most = 1-sv[0], 1+sv[0]
        e = left[:, 0] / np.sqrt(p)
        f = right_t[0] / np.sqrt(q)
        verify = [np.sum(paired[0] * (e[:, None] + sign*f[None, :])**2)/2 for sign in (-1, 1)]
        max_sharp_error = max(max_sharp_error, *np.abs(np.array(verify)-[least, most]))
        cash = np.sum(np.abs(paired - independent))/4
        threshold = rng.normal()
        decisions = e[:, None]+f[None, :]>threshold
        max_checkerboard = max(max_checkerboard, abs(np.sum((paired-independent)[0]*decisions))-cash)
    from scipy.optimize import linprog

    constraints = np.vstack([np.kron(np.eye(3), np.ones((1, 3))), np.tile(np.eye(3), (1, 3))])
    worst_oracle_error = 0
    for _ in range(60):
        p, q = rng.dirichlet([1, 1, 1], size=2)
        g, h = rng.normal(size=(2, 3))
        e, f = g / p - g.sum(), h / q - h.sum()
        costs = (e[:, None] + f[None, :])**2
        solution = linprog(costs.ravel(), A_eq=constraints, b_eq=np.r_[p, q], bounds=(0, None))
        assert solution.success
        exact = antimonotone_variance(g[None], h[None], p[None], q[None])
        worst_oracle_error = max(worst_oracle_error, abs(exact - solution.fun) / max(1, exact))
    assert max(max_checkerboard, max_sharp_error, worst_oracle_error) < 1e-10
    return {"sharp_variance_realizations": 1200, "max_endpoint_discrepancy": max_sharp_error,
            "max_threshold_cycle_bound_violation": max_checkerboard, "oracle_transport_programs": 60,
            "max_oracle_program_scaled_discrepancy": worst_oracle_error}


def independent():
    locked = json.loads(LOCK.read_text())
    tab = pd.read_csv(OUT/"native_pair_subjects.csv", dtype={"subject": str}, float_precision="round_trip")
    result = {}
    for cohort, rows in tab.groupby("cohort", sort=True):
        path, digest = get_source(cohort)
        assert rows.archive_sha256.eq(digest).all()
        members = archive_subjects(path)
        report = {}
        with ZipFile(path) as archive:
            rows = rows.sort_values("subject").iloc[[0, -1]]
            for row in rows.itertuples(index=False):
                chunks, possible = independent_subject(archive, members[row.subject])
                assert len(chunks) == row.eligible and possible == row.possible
                independent_mse = masked_outcomes(chunks, locked)
                err = np.abs(independent_mse - [row.sse_paired, row.sse_independent])
                assert err.max() < 1e-11, (row.subject, err)
                report[row.subject] = {"windows": len(chunks), "max_mse_discrepancy": float(err.max())}
        result[cohort] = report
    return {"independently_rebuilt": result, **sharp_checks()}


def antimonotone_variance(g, h, p, q):
    """Minimum variance over all couplings of the prescribed marginals."""
    e = g/p - g.sum(axis=1, keepdims=True)
    f = h/q - h.sum(axis=1, keepdims=True)
    rows = np.argsort(e, axis=1, kind="stable")
    cols = np.argsort(-f, axis=1, kind="stable")
    p = np.take_along_axis(p, rows, axis=1)
    q = np.take_along_axis(q, cols, axis=1)
    p_start = np.column_stack([np.zeros(len(p)), p[:, 0], p[:, 0] + p[:, 1]])
    q_start = np.column_stack([np.zeros(len(q)), q[:, 0], q[:, 0] + q[:, 1]])
    overlap = np.minimum((p_start+p)[:, :, None], (q_start+q)[:, None, :])
    overlap -= np.maximum(p_start[:, :, None], q_start[:, None, :])
    residual = np.take_along_axis(e, rows, axis=1)[:, :, None] + np.take_along_axis(f, cols, axis=1)[:, None, :]
    return float(np.sum(np.maximum(overlap, 0)*residual**2))


def oracle_headroom():
    """Post-hoc oracle: choose the same kind of move after inspecting forbidden residuals."""
    locked = json.loads(LOCK.read_text())
    subjects = pd.read_csv(OUT / "native_pair_subjects.csv", dtype={"subject": str}, float_precision="round_trip")
    by_cohort = {}
    for cohort, rows in subjects.groupby("cohort", sort=True):
        path, digest = get_source(cohort)
        assert rows.archive_sha256.eq(digest).all()
        members = archive_subjects(path)
        means = []
        with ZipFile(path) as archive:
            for name in rows.subject:
                examples = read_subject(archive, members[name])
                active, p_forecast, ridge = forecast(examples, locked["model"])
                sums = np.zeros(3)
                for k_bin, flag in enumerate((False, True)):
                    mask = active == flag
                    if not mask.any():
                        continue
                    moment = locked["moments"][k_bin]
                    anchor = ridge[mask, :3] + np.asarray(moment["anchor_correction"]).reshape(6, 6)[:3]
                    target = examples[3][mask, :3]
                    D = (ridge[mask, :3] - p_forecast[mask, :3])/9
                    p, q, indep, _ = native_setup(D, np.asarray(moment["covariance"])[:18, :18])
                    components = np.sum((target-anchor)*D, axis=1)
                    G, H = components[:, :3], components[:, 3:]
                    _, oracle = paired_plan(p, q, G[:, :, None]*H[:, None, :])
                    centered = (G/p-G.sum(axis=1, keepdims=True))[:, :, None] + (
                                H/q-H.sum(axis=1, keepdims=True))[:, None, :]
                    sums[:2] += [np.sum(d*centered**2) for d in (indep, oracle)]
                    sums[2] += antimonotone_variance(G, H, p, q)
                means.append(sums/len(active))
        first, oracle, full = np.mean(means, axis=0)
        assert full <= oracle <= first
        observed = rows.sse_independent.mean()
        np.testing.assert_allclose(first, observed, atol=1e-12)
        by_cohort[cohort] = {"guarded_one_cycle_oracle_rmse_ratio": float(np.sqrt(oracle/first)),
                             "unguarded_all_couplings_oracle_rmse_ratio": float(np.sqrt(full/first)),
                             "frozen_rmse_ratio": float(np.sqrt(rows.sse_paired.mean()/first))}
    return by_cohort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", action="store_true")
    opts = parser.parse_args()
    if opts.oracle:
        output = oracle_headroom()
        target = "native_pair_oracle.json"
    else:
        output = independent()
        target = "native_pair_replay.json"
    payload = json.dumps(output, indent=2) + "\n"
    (OUT/target).write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
