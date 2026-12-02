"""Certify paid batch verification using stratified random audits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
from scipy.optimize import linprog
from scipy.stats import hypergeom

from finite_counts import first_true
from native_chrono import SUBSETS
from native_stop import ERR_TOL, PAIR_ID, estimates, system, weather_case
from native_triplet import FIT, OLD
from ndbc_deployment import ROOT, fetch

SOURCE = Path("configs/icml/native_paid_bounds_sources.json")
RESULT = Path("results/icml/native_paid_bounds.json")


def keys():
    stations = json.loads(Path("configs/icml/native_chrono.json").read_text())["weather"]["test"]
    return [(region, station, year) for year in (2011, 2025) for region, station, _ in stations]


def source_record(key):
    try:
        path = fetch(key)
    except HTTPError as exc:
        if exc.code != 404:
            raise
        return dict(key=key, unavailable=404)
    return dict(key=key, sha256=sha256(path.read_bytes()).hexdigest())


def source_manifest():
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(source_record, keys()))
    SOURCE.write_text(json.dumps(records, indent=2) + "\n")


def replay_rank(issued, anchor, target, transform):
    # The four-frame ranking can be computed on an array with the suffix erased.
    prefix = target.copy()
    prefix[:, 12:] = anchor[:, 12:]
    predicted, var = estimates(issued, anchor, prefix, transform)
    values = predicted[:, 4]
    winner = values.argmin(axis=1)
    sd = np.sqrt(np.maximum(var[:, 4], 1e-24))
    gap = values - np.take_along_axis(values, winner[:, None], axis=1)
    std_gap = gap / np.take_along_axis(sd, PAIR_ID[winner], axis=1)
    std_gap[np.arange(len(values)), winner] = np.inf
    confidence = std_gap.min(axis=1)
    return confidence,winner


def replay_window(issued, anchor, target, transform):
    confidence,winner = replay_rank(issued,anchor,target,transform)
    full = ((target[..., None] - issued)**2).mean(axis=1)
    loss = full[np.arange(len(values)), winner] - full.min(axis=1)
    return confidence, loss


def bounds(size, pilots, successes, alpha=0.05/16):
    low, high = int(successes), int(size - pilots + successes)
    lo = first_true(low, high, lambda k: hypergeom.sf(successes - 1, size, k, pilots) > alpha)
    hi = first_true(low, high + 1, lambda k: hypergeom.cdf(successes, size, k, pilots) <= alpha) - 1
    return lo - successes, hi - successes


def allocation(hits, lower, upper, fraction):
    # Against stratum i, all other unknown totals are worst at their lower endpoint.
    rows, rhs = [], []
    for i in range(len(hits)):
        for endpoint in (lower[i], upper[i]):
            adversary = lower.copy()
            adversary[i] = endpoint
            rows.append(np.r_[-adversary, hits[i] + endpoint])
            rhs.append(hits.sum())
    sol = linprog([0]*len(hits) + [-1], A_ub=rows, b_ub=rhs,
                  A_eq=[np.r_[np.ones(len(hits)), 0]], b_eq=[fraction],
                  bounds=(0, 1), method="highs")
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x[:-1], sol.x[-1]


def certified(p, hits, lower, upper):
    ratios = [1.]
    for totals in product(*zip(lower, upper)):
        denom = max(hits + totals)
        if denom:
            ratios.append((hits.sum() + p @ totals)/denom)
    return float(min(ratios))


def outcome(year, conf, regret):
    size = len(conf)//4
    if size < 10:
        raise ValueError("Too few eligible windows to allocate the pilot budget")
    # Freeze tie order and trim before sorting using prefix data alone.
    indices = np.argsort(conf[:4*size], kind="stable").reshape(4, size)
    rng = np.random.default_rng(191707 + year)
    pilots = int(np.ceil(.05*size))
    shuffled = np.stack([rng.permutation(group) for group in indices])
    pilot_ids, rest = shuffled[:, :pilots], shuffled[:, pilots:]
    pilot_losses = regret[pilot_ids]
    hits = (pilot_losses > ERR_TOL).sum(axis=1)
    lower, upper = np.array([bounds(size, pilots, int(x)) for x in hits], dtype=float).T
    fraction = (size - 4*pilots)/(size - pilots)
    robust, ratio = allocation(hits, lower, upper, fraction)
    assert abs(ratio - certified(robust, hits, lower, upper)) < 1e-8
    plug = np.zeros(4)
    plug[hits.argmax()] = fraction
    margin = np.array([fraction, 0., 0., 0.])
    policies = dict(robust=robust, empirical=plug, uniform=np.full(4, fraction/4), margin=margin)
    # All decisions are now fixed. Unopened labels enter only to evaluate them.
    hidden = regret[rest]
    remain_hits = (hidden > ERR_TOL).sum(axis=1)
    totals = hits + remain_hits
    reported = {}
    for name, prob in policies.items():
        expected = hits.sum() + prob @ remain_hits
        reported[name] = dict(inclusion=prob.tolist(), certificate=certified(prob, hits, lower, upper),
                              expected_corrections=float(expected), realized_population_ratio=float(expected/totals.max()) if totals.max() else None,
                              expected_residual_excess_mse=float((1-prob) @ hidden.sum(axis=1)/(4*size)))
    # Systematic rounding preserves each expected count and the exact total.
    ends = np.r_[0., np.cumsum(robust)*(size - pilots)]
    counts = np.diff(np.floor(ends + rng.random()).astype(int))
    assert counts.sum() + 4*pilots == size
    # Conditional on pilot identities the remaining order is uniform within stratum.
    corrected = int(hits.sum() + sum(np.sum(row[:k] > ERR_TOL) for row, k in zip(hidden, counts)))
    direct = int(totals[0])
    main = reported["robust"]
    return dict(windows=4*size, excluded_tail=len(conf)-4*size, stratum_size=size, pilots_each=pilots,
                target_frames_requested=4*(4*size) + 2*size, full_target_frames=6*(4*size),
                pilot_hits=hits.tolist(), remaining_intervals=np.c_[lower,upper].astype(int).tolist(),
                remaining_hits=remain_hits.tolist(), simultaneous_cover=bool(np.all((lower<=remain_hits)&(remain_hits<=upper))),
                policies=reported, robust_realized_corrections=corrected, realized_counts_after_pilot=counts.tolist(),
                direct_unpiloted_corrections=direct, uniform_unpiloted_expected=float(totals.sum()/4),
                unpiloted_best_stratum=int(totals.max()), individual_oracle=int(min(size, totals.sum())),
                direct_unpiloted_residual_excess_mse=float(regret[indices[1:]].sum()/(4*size)),
                substantive_gate=bool(4*size>=1000 and ratio>=.75 and
                                      ratio>=.05+max(reported[n]["certificate"] for n in ("empirical","uniform"))),
                direct_margin_gate=bool(direct>0 and main["expected_corrections"]>=1.05*direct))


def archive_windows(records, year, evaluator=replay_window):
    ROOT.mkdir(parents=True, exist_ok=True)
    fit, old = [json.loads(p.read_text()) for p in (FIT, OLD)]
    transform = system(np.asarray(old["moments"]["covariance"])[:18,:18], SUBSETS)
    observations, metadata = [], []
    for record in records:
        key = record["key"]
        if key[2] != year:
            continue
        if "unavailable" in record:
            metadata.append(dict(unit=key[1], exclusion="publisher HTTP 404"))
            continue
        path = fetch(key)
        row, scores = weather_case(key, path, fit, old, transform, "archive", evaluator)
        if row["sha256"] != record["sha256"]:
            raise ValueError(f"Unexpected source revision at {key}")
        metadata.append(row)
        if scores is not None:
            observations.append(scores)
    confidence, losses = (np.concatenate(v) for v in zip(*observations))
    return metadata, confidence, losses


def run():
    records = json.loads(SOURCE.read_text())
    assert [r["key"] for r in records] == [list(key) for key in keys()]
    result = {}
    for year in (2011, 2025):
        metadata, confidence, losses = archive_windows(records, year)
        result[str(year)] = dict(sources=metadata, **outcome(year, confidence, losses))
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "stats"))
    if parser.parse_args().action == "run":
        run()
    for year, result in json.loads(RESULT.read_text()).items():
        print(year, {k: v for k, v in result.items() if k != "sources"})
