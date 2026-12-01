"""Check masked score reconstruction against a primal independent decoder."""

from datetime import datetime, timedelta, timezone
import gzip
from io import BytesIO
from itertools import combinations
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from joint_decode import MASKS, fit_fixed_decoder, inverse_probability_weights
from joint_decode_data import DATA, DSA_MEMBER, NOAA_DATA


OUT = Path("results/icml")


def weighted_primal(estimate, probability, covariance, masks):
    constraint, scales = [], []
    for prob, ids in zip(probability, masks):
        scale = np.linalg.cholesky(covariance[np.ix_(ids, ids)])
        block = np.zeros((len(covariance), len(ids)))
        block[ids] = np.sqrt(prob) * np.linalg.solve(scale.T, np.eye(len(ids)))
        constraint.append(block)
        scales.append(scale)
    stacked = np.concatenate(constraint, axis=1)
    parts = np.linalg.lstsq(stacked, estimate, rcond=None)[0].reshape(len(masks), -1)
    return np.stack([np.linalg.solve(L.T, b)/np.sqrt(p) for L, b, p in zip(scales, parts, probability)])


def exact_check():
    rng = np.random.default_rng(111601)
    worst, norm_error, optimum_error = 0., 0., 0.
    for i in range(60):
        dims = 3 + i % 6
        axes = 2 + (i // 6) % (dims - 1)
        all_masks = tuple(combinations(range(dims), axes))
        ids = rng.choice(len(all_masks), min(dims*2, len(all_masks)), replace=False)
        masks = np.array([all_masks[idx] for idx in ids])
        # Add the deterministic cyclic masks to ensure every target coordinate can be covered.
        rows = (np.arange(dims)[:, None] + np.arange(axes)) % dims
        masks = np.vstack([masks, rows])
        raw = rng.normal(size=(dims, dims))
        C = raw.T @ raw / dims + .4*np.eye(dims)
        p = rng.dirichlet(np.ones(len(masks))*2)
        d = rng.normal(size=dims)
        numerator = fit_fixed_decoder(d[None], p[None], C, masks)[0]
        estimate = weighted_primal(d, p, C, masks)
        worst = max(worst, float(np.max(abs(numerator-estimate))))
        ht = inverse_probability_weights(d[None], p[None], masks)[0]
        norm_price = sum(prb*(w@w - b@b) for prb, w, b in zip(p, estimate, ht))
        norm_error = max(norm_error, abs(norm_price - np.sum(p[:, None]*(estimate-ht)**2)))
        gain = sum(prob*(b @ C[np.ix_(idx, idx)] @ b - w @ C[np.ix_(idx, idx)] @ w)
                   for idx, prob, w, b in zip(masks, p, estimate, ht))
        proof = sum(prob*(b-w) @ C[np.ix_(idx, idx)] @ (b-w) for idx, prob, w, b in zip(masks, p, estimate, ht))
        optimum_error = max(optimum_error, abs(gain-proof))
    assert max(worst, norm_error, optimum_error) < 1e-10
    return {"random_primal_problems":60, "largest_coefficient_discrepancy":worst,
            "largest_trace_price_discrepancy":norm_error, "largest_optimality_identity_discrepancy":optimum_error}


def cross_group_strength(covariance):
    left = np.linalg.cholesky(covariance[:9, :9])
    right = np.linalg.cholesky(covariance[9:, 9:])
    scaled = np.linalg.solve(right, np.linalg.solve(left, covariance[:9, 9:]).T).T
    return float(np.linalg.svd(scaled, compute_uv=False)[0])


def verify_cross_group_bound():
    rng = np.random.default_rng(437918)
    max_equal, worst_slack = 0., 0.
    for _ in range(60):
        square = rng.normal(size=(18, 18))
        C = square.T @ square + .2 * np.eye(18)
        neutral = C.copy()
        neutral[:9, 9:] = 0
        neutral[9:, :9] = 0
        p = np.outer(*rng.dirichlet([2,2,2], size=2)).reshape(1, 9)
        D = rng.normal(size=(1, 18))
        simple = inverse_probability_weights(D, p)
        isolated = fit_fixed_decoder(D, p, neutral)
        max_equal = max(max_equal, float(np.max(np.abs(simple - isolated))))
        optimized = fit_fixed_decoder(D, p, C)
        risk = np.empty(2)
        for index, weights in enumerate((simple, optimized)):
            e = np.tile(-D, (9, 1))
            for j, mask in enumerate(MASKS):
                e[j, mask] += weights[0, j]
            risk[index] = np.einsum("ni,ij,nj,n->", e, C, e, p[0])
        slack = (1-cross_group_strength(C)**2)*risk[0]-risk[1]
        worst_slack = max(worst_slack, float(slack))
    assert max(max_equal, worst_slack) < 1e-10
    return {"cross_group_bound_checks":60, "block_independence_weight_discrepancy":max_equal,
            "largest_cross_group_bound_violation":worst_slack}

def parse_weather(path, year):
    records = {}
    with gzip.open(path, "rt", encoding="ascii") as source:
        header = source.readline().split()
        fields = [header.index(field) for field in ("WSPD", "PRES", "ATMP")]
        for row in source:
            if row.startswith("#") or not row.strip():
                continue
            values = row.split()
            recorded = datetime(*map(int, values[:5]), tzinfo=timezone.utc)
            if recorded.year == year:
                hour = recorded.replace(minute=0)
                if hour not in records or recorded >= records[hour][0]:
                    records[hour] = recorded, [math.nan if values[j] == "MM" else float(values[j]) for j in fields]
    first = datetime(year, 1, 1, tzinfo=timezone.utc)
    count = 2*(datetime(year+1, 1, 1, tzinfo=timezone.utc)-first).days
    blocks = []
    features = []
    for episode in range(count):
        start = first + timedelta(hours=12*episode)
        burst = [records.get(start+timedelta(hours=i)) for i in range(12)]
        if any(row is None for row in burst):
            continue
        clocks, samples = zip(*burst)
        if not all(1800 <= (b-a).total_seconds() <= 5400 for a, b in zip(clocks, clocks[1:])):
            continue
        if not all(0 <= w <= 100 and w != 99 and 850 <= p <= 1100 and -80 <= t <= 65 for w,p,t in samples):
            continue
        samples = (np.asarray(samples) - [8, 1013, 15])/[5, 8, 4]
        at = start + timedelta(hours=2)
        day, season = math.tau * at.hour / 24, math.tau*(at.timetuple().tm_yday-1)/365.25
        anchor = samples[2]
        features.append(np.r_[anchor, samples[0]-anchor, samples[1]-anchor,
                              math.sin(day), math.sin(season), math.cos(day), math.cos(season)])
        blocks.append(samples)
    dense = np.stack(blocks)
    return np.stack(features), np.tile(dense[:, 2], (1, 9)), dense[:, 3:].reshape(len(dense), -1), count


def parse_motion(subject):
    path = DATA / "dsa.zip"
    with ZipFile(path) as outer:
        nested = [f for f in outer.namelist() if Path(f).name == "data.zip"]
        archive = ZipFile(BytesIO(outer.read(nested[0]))) if nested else outer
        try:
            ids = sorted(f for f in archive.namelist() if (m := DSA_MEMBER.search(f)) and m[1] == subject[1:])
            list_samples = []
            for name in ids:
                data = np.fromstring(archive.read(name).decode("ascii").replace("\r","").replace("\n", ","), sep=",")
                assert data.size == 125*45
                data = data.reshape(125,45)[:, [0,1,2,27,28,29]]
                if np.isfinite(data).all():
                    list_samples.extend([data[:60], data[60:120]])
        finally:
            if nested:
                archive.close()
    sample = np.stack(list_samples)
    known = sample[:, 15]
    x = np.concatenate([known, *(sample[:, i]-known for i in range(8, 15))], axis=1)
    target = np.concatenate([sample[:, times][:, :, cols].reshape(len(x), 9)
                             for times in ([18, 21, 24], [30, 36, 42])
                             for cols in (slice(0,3), slice(3,6))], axis=1)
    return x, np.tile(known.reshape(len(x), 2, 3).repeat(3, axis=1).reshape(len(x), 18), (1, 2)), target, 2*len(ids)


def direct_mse(features, P, values, lock):
    model = lock["model"]
    fit = ((features - model["feature_mean"]) / model["feature_std"]) @ model["slope"] + model["intercept"]
    R = (P + fit)[:, :18]
    Y = values[:, :18]
    P = P[:, :18]
    A = R + np.array(lock["moments"]["center"][:18])
    C = np.asarray(lock["moments"]["covariance"])[:18, :18]
    robust = C + np.trace(C)*.05/18*np.eye(18)
    d = (R-P)/9
    truth = ((Y-P)**2-(Y-R)**2).mean(axis=1)
    audit_anchor = ((A-P)**2-(A-R)**2).mean(axis=1)
    sums = np.zeros(2)
    for row in range(len(Y)):
        p = np.empty((2, 3))
        for group in range(2):
            for axis in range(3):
                selected = 9*group + axis + np.arange(3)*3
                v = d[row, selected]
                p[group, axis] = np.linalg.norm(np.linalg.cholesky(C[np.ix_(selected, selected)]).T @ v)
        percentile = .99 * p/p.sum(axis=1)[:, None] + .01/3
        law = np.outer(*percentile).ravel()
        w = weighted_primal(d[row], law, robust, MASKS)
        for j, ids in enumerate(MASKS):
            a, b = divmod(j, 3)
            incl = np.repeat([percentile[0, a], percentile[1, b]], 3)
            ipw = d[row, ids] / incl
            err = audit_anchor[row] + np.stack([w[j], ipw]) @ (Y[row, ids] - A[row, ids]) - truth[row]
            sums += law[j] * err**2
    return sums/len(Y)


def replay():
    summary = {**exact_check(), **verify_cross_group_bound()}
    for cohort in ("weather", "motion"):
        table = pd.read_csv(OUT / f"joint_decode_{cohort}_sources.csv", float_precision="round_trip")
        registered = table[table.observed > 0].sort_values("source").iloc[[0, -1]]
        lock = json.loads(Path(f"configs/icml/joint_decode_{cohort}_lock.json").read_text())
        C = np.asarray(lock["moments"]["covariance"])[:18, :18]
        regularized = C + .05 * np.trace(C) / 18 * np.eye(18)
        summaries = {"pilot_cross_group_strength":cross_group_strength(regularized), "raw_replay": {}}
        for row in registered.itertuples(index=False):
            if cohort == "weather":
                station, year = row.source.split("-")
                features, naive, observed, expected = parse_weather(NOAA_DATA/f"{station}h{year}.txt.gz", int(year))
            else:
                features, naive, observed, expected = parse_motion(row.source)
            assert len(observed) == row.observed and expected == row.possible
            actual = direct_mse(features, naive, observed, lock)
            discrepancy = float(np.max(abs(actual - [row.audit_sse_joint,row.audit_sse_ht])))
            assert discrepancy < 1e-10, (row.source, discrepancy)
            summaries["raw_replay"][row.source] = {"windows":len(observed), "largest_mse_discrepancy":discrepancy}
        summary[cohort] = summaries
    return summary


if __name__ == "__main__":
    text = json.dumps(replay(), indent=2) + "\n"
    (OUT/"joint_decode_replay.json").write_text(text)
    print(text, end="")
