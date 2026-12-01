"""Retrospective causal readout check on the two previously opened NOAA cohorts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_decode import native_probabilities
from joint_decode_data import read_weather, weather_members
from joint_decode_experiment import AUDIT, LATER, expected_regret, forecast, locked_file, score
from native_minimax import noise_neutral_coupling
from ndbc_deployment import ROOT, fetch
from spectral_guard_experiment import members


OUT = Path("results/icml")
TABLE = OUT/"native_adaptive_weather_sites.csv"
SUMMARY = OUT/"native_adaptive_weather.json"
AXES = np.array([np.arange(i, 9, 3) for i in range(3)])
POLICIES = ("independent", "coupled", "sequential")


def sources(keys):
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch, keys))
    return [read_weather(path, *key) for key, path in zip(keys, paths)]


def context(first, cholesky):
    observed = first[:, AXES].transpose(1, 2, 0)
    return (np.linalg.solve(cholesky, observed)**2).sum(axis=1).T


def leading(lengths, probability):
    diagonal = (lengths**2/probability)[..., None, :]*np.eye(3)
    matrix = diagonal - lengths[..., None, :]*lengths[..., :, None]
    return np.linalg.eigvalsh(matrix)[..., -1]


def fit_regimes(lock, cholesky):
    pilot = [s for s in sources(weather_members("pilot")) if len(s.future)]
    residuals = [(s.future - forecast(s, lock["model"]) - lock["moments"]["center"])[:, AUDIT] for s in pilot]
    histories = [context(r[:, :9], cholesky) for r in residuals]
    labels = np.median(np.concatenate(histories), axis=0)
    moments = np.empty((3, 2, 3, 3, 3))
    for i in range(3):
        for regime in (0, 1):
            local = []
            for state, u in zip(histories, residuals):
                subset = (state[:, i] > labels[i]) == regime
                if np.any(subset):
                    v = u[subset, 9:][:, AXES]
                    local.append(np.einsum("nji,njk->jik", v, v)/len(v))
            moments[i, regime] = np.mean(local, axis=0)
    return labels, moments


def proposal(moments, state, contrast):
    local = contrast[:, AXES]
    mass = np.sqrt(np.maximum(0., np.einsum("nki,nkij,nkj->nk", local, moments[state], local)))
    total = mass.sum(axis=1, keepdims=True)
    return .99*np.divide(mass, total, where=total > 0, out=np.full_like(mass, 1./3)) + .01/3


def clip(initial, target, cap, length):
    low = np.where(leading(length, target) <= cap, 1., 0.)
    high = np.ones_like(low)
    displacement = target-initial
    for _ in range(40):
        mid = (low+high)/2
        keep = leading(length, initial+mid[:, None]*displacement) <= cap*(1+5e-13)
        low, high = np.where(keep, mid, low), np.where(keep, high, mid)
    return initial+low[:, None]*displacement


def estimate(source, lock, covariance, cholesky, threshold, regime_moments):
    ridge = forecast(source, lock["model"])
    moment = lock["moments"]
    anchor = ridge+moment["center"]
    residual = (source.future-anchor)[:, AUDIT]
    d = (ridge-source.persistence)[:, AUDIT]/9
    original = native_probabilities(d, covariance)
    product = original.reshape(-1, 3, 3)
    p, q = product.sum(axis=2), product.sum(axis=1)
    contrast_first, contrast_second = d[:, :9], d[:, 9:]
    first_lengths = np.linalg.norm(contrast_first[:, AXES], axis=2)
    second_lengths = np.linalg.norm(contrast_second[:, AXES], axis=2)
    cap = np.maximum(leading(first_lengths, p), leading(second_lengths, q))
    first = residual[:, :9]
    states = context(first, cholesky) > threshold
    conditionals = []
    for i in range(3):
        target = proposal(regime_moments[i], states[:, i].astype(int), contrast_second)
        zero = np.all(first[:, AXES[i]] == 0, axis=1)
        target[zero] = q[zero]
        conditionals.append(clip(q, target, cap, second_lengths))
    adjusted = np.stack(conditionals, axis=1)
    conditional_variance = leading(second_lengths[:, None, :], adjusted)
    limit = np.divide(conditional_variance, cap[:, None], where=cap[:, None] > 0,
                      out=np.ones_like(conditional_variance))
    assert limit.max() <= 1+5e-10
    coupling = np.stack([noise_neutral_coupling(v, law, covariance) for v, law in zip(d, original)])
    coupling = coupling.reshape(-1, 3, 3)

    a, b = ((u*v)[:, AXES].sum(axis=2)
            for u, v in ((first, contrast_first), (residual[:, 9:], contrast_second)))
    exact = a.sum(axis=1)+b.sum(axis=1)
    later = score(source.future, source.persistence, ridge, LATER)
    zero_score = score(anchor, source.persistence, ridge, AUDIT)
    out = {"max_conditional_variance_ratio": float(limit.max())}
    for name, law, q_decoder in zip(POLICIES, (product, coupling, p[:, :, None]*adjusted),
                                    (q[:, None, :], q[:, None, :], adjusted)):
        estimated = a[:, :, None]/p[:, :, None]+b[:, None, :]/q_decoder
        np.testing.assert_allclose((law*estimated).sum(axis=(1,2)), exact, rtol=1e-11, atol=1e-11)
        out[f"sse_{name}"] = float((law*(estimated-exact[:, None, None])**2).sum(axis=(1,2)).mean())
        g = moment["later_offset"] + moment["later_slope"]*(zero_score[:, None, None]+estimated)
        out[f"later_{name}"] = float(expected_regret(law.reshape(-1, 9), g.reshape(-1, 9), later).mean())
    return out


def summary(table):
    result = {"exploratory": True}
    random = np.random.default_rng(79531)
    for cohort, source in table.groupby("cohort"):
        valid = source.loc[source.windows.gt(0)]
        regions = valid.groupby("group").mean(numeric_only=True)
        mean = regions.mean()
        sample = random.integers(len(regions), size=(50_000, len(regions)))
        l = regions[["sse_sequential", "sse_coupled"]].to_numpy()[sample].mean(axis=1)
        result[cohort] = {
            "usable_sites": len(valid), "windows": int(valid.windows.sum()), "groups": len(regions),
            "audit_rmse": {name: float(np.sqrt(mean[f"sse_{name}"])) for name in POLICIES},
            "later_regret": {name: float(mean[f"later_{name}"]) for name in POLICIES},
            "sequential_vs_coupled_rmse_interval": np.quantile(np.sqrt(l[:, 0]/l[:, 1]), [.025,.975]).tolist(),
            "maximum_conditional_variance_ratio": float(valid.max_conditional_variance_ratio.max()),
        }
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    SUMMARY.write_text(payload)
    print(payload, end="")


def replay():
    lock = json.loads(locked_file("weather").read_text())
    C = np.array(lock["moments"]["covariance"])[:18, :18]
    cholesky = np.linalg.cholesky(np.stack([C[np.ix_(ids, ids)] for ids in AXES])+1e-8*np.eye(3))
    threshold, regimes = fit_regimes(lock, cholesky)
    out = []
    for cohort, keys in (("weather2022", members()), ("weather2025", weather_members("test"))):
        for source in sources(keys):
            n = len(source.future)
            row = {"cohort": cohort, "site": source.metadata["source"], "group": source.metadata["group"],
                   "windows": n, "sha256": source.metadata["sha256"]}
            if n:
                row.update(estimate(source, lock, C, cholesky, threshold, regimes))
            out.append(row)
    frame = pd.DataFrame(out)
    frame.to_csv(TABLE, index=False)
    summary(frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "stats"))
    if parser.parse_args().mode == "replay":
        replay()
    else:
        summary(pd.read_csv(TABLE, float_precision="round_trip"))
