"""Confirm the minimax-variance restriction on new weather stations and year."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_decode import MASKS, REGULARIZATION, conditional_updates, native_probabilities
from joint_decode_data import NOAA_DATA, read_weather, weather_members
from joint_decode_experiment import AUDIT, LATER, RESULTS, expected_regret, forecast, hash_code, locked_file, score, selection_regret
from ndbc_deployment import fetch
from spectral_guard import error_matrix, solve


YEAR = 2022
STATIONS = {
    "new_england": ("44005", "44017", "44018"),
    "western_atlantic": ("41008", "41040", "41049"),
    "gulf": ("42035", "42036", "42039"),
    "pacific_northwest": ("46027", "46015", "46002"),
    "california": ("46012", "46028", "46042"),
    "alaska": ("46061", "46080", "46035"),
    "central_pacific": ("mokh1", "klih1", "kwhh1"),
    "great_lakes": ("45004", "45006", "45012"),
}
PROTOCOL = Path("configs/icml/spectral_guard.md")
SEAL = PROTOCOL.with_suffix(".json")
SOURCES = RESULTS / "spectral_guard_sources.csv"
SUMMARY = RESULTS / "spectral_guard.json"


def members():
    return [(region, station, YEAR) for region, stations in STATIONS.items() for station in stations]


def signature():
    paths = [PROTOCOL, locked_file("weather"), *(Path(__file__).with_name(name) for name in
             ("spectral_guard.py", "spectral_guard_experiment.py", "ndbc_deployment.py"))]
    return {str(path.resolve().relative_to(Path.cwd())): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def seal():
    old = {station.lower() for split in ("training", "pilot", "test")
           for _, station, _ in weather_members(split)}
    tests = {station for _, station, _ in members()}
    if len(tests) != len(members()) or old & tests or any(NOAA_DATA.glob(f"*h{YEAR}.txt.gz")):
        raise ValueError("The station-year candidates must be new and unopened")
    with SEAL.open("x") as output:
        json.dump({"members": members(), "sha256": signature()}, output, indent=2)
        output.write("\n")


def evaluate(source, lock):
    ridge = forecast(source, lock["model"])
    naive, truth = source.persistence, source.future
    moment = lock["moments"]
    covariance = np.asarray(moment["covariance"])
    C = covariance[AUDIT, AUDIT]
    regularized = C + REGULARIZATION*np.trace(C)/len(C)*np.eye(len(C))
    anchor = ridge + moment["center"]
    residual = (truth - anchor)[:, AUDIT]
    contrast = (ridge - naive)[:, AUDIT] / 9
    base_a, base_b = (score(anchor, naive, ridge, target) for target in (AUDIT, LATER))
    truth_a, truth_b = (score(truth, naive, ridge, target) for target in (AUDIT, LATER))
    p = native_probabilities(contrast, C)
    ip, joint, guard, step, projected = solve(contrast, p, C)
    error = {}
    trace_price = 0.
    columns = {}
    for label, weights in (("ht", ip), ("joint", joint), ("guard", guard)):
        estimate = base_a[:, None] + np.einsum("nki,nki->nk", weights, residual[:, MASKS])
        np.testing.assert_allclose((p*estimate).sum(axis=1), truth_a, atol=1e-11, rtol=1e-11)
        columns[f"audit_sse_{label}"] = np.sum(p*(estimate-truth_a[:, None])**2, axis=1)
        columns[f"later_regret_{label}"] = expected_regret(
            p, moment["later_offset"] + moment["later_slope"]*estimate, truth_b)
        embedded = error_matrix(weights, contrast, p)
        error[label] = embedded @ embedded.transpose(0, 2, 1)
        columns[f"pilot_risk_{label}"] = np.einsum("nij,ij->n", error[label], regularized)
        if label == "guard":
            trace_price = np.einsum("nk,nki,nki->n", p, weights-ip, weights-ip)
            np.testing.assert_allclose(np.trace(error[label]-error["ht"], axis1=1, axis2=2),
                                       trace_price, atol=1e-13, rtol=1e-10)
    full_b = np.zeros_like(truth)
    full_b[:, LATER] = (ridge - naive)[:, LATER] / 4.5
    by_mask, best_b = conditional_updates(covariance, full_b, residual)
    columns["later_regret_conditional_best"] = selection_regret(base_b + best_b, truth_b)
    columns["later_regret_conditional_same_masks"] = expected_regret(p, base_b[:, None] + by_mask, truth_b)
    columns["trace_price"] = trace_price
    columns["guard_step"] = step
    columns["projected_fraction"] = projected
    top_ht = np.linalg.eigvalsh(error["ht"])[:, -1]
    diagnostics = {}
    for name in ("joint", "guard"):
        top = np.linalg.eigvalsh(error[name])[:, -1]
        columns[f"worst_variance_{name}"] = top
        diagnostics[f"max_worst_ratio_{name}"] = float(
            np.divide(top, top_ht, out=np.ones_like(top), where=top_ht > 0).max())
    columns["worst_variance_ht"] = top_ht
    return {name: float(value.mean()) for name, value in columns.items()} | diagnostics


def summarize(rows):
    valid = rows.loc[rows.observed.gt(0)]
    grouped = valid.groupby("group").mean(numeric_only=True)
    means = grouped.mean()
    rng = np.random.default_rng(61048)
    replicates = rng.integers(len(grouped), size=(50_000, len(grouped)))

    def interval(values):
        return np.quantile(values, [.025, .975]).tolist()

    audit = {name: float(np.sqrt(means[f"audit_sse_{name}"])) for name in ("ht", "joint", "guard")}
    pairs = grouped[["audit_sse_guard", "audit_sse_ht"]].to_numpy()
    replicates_audit = pairs[replicates].mean(axis=1)
    later = {name.removeprefix("later_regret_"): float(value) for name, value in means.items()
             if name.startswith("later_regret_")}
    paired_later = (grouped.later_regret_guard-grouped.later_regret_ht).to_numpy()
    output = {
        "sources_scheduled": len(rows), "sources_usable": len(valid), "groups": len(grouped),
        "eligible_windows": int(valid.observed.sum()), "possible_windows": int(rows.possible.sum()),
        "excluded": rows.loc[rows.observed.eq(0), ["source", "exclusion_reason"]].to_dict("records"),
        "primary_audit_ratio": audit["guard"]/audit["ht"],
        "primary_audit_ratio_group_interval": interval(np.sqrt(replicates_audit[:, 0]/replicates_audit[:, 1])),
        "primary_by_group": np.sqrt(grouped.audit_sse_guard/grouped.audit_sse_ht).to_dict(),
        "audit_rmse": audit, "later_regret": later,
        "later_difference": later["guard"]-later["ht"],
        "later_difference_group_interval": interval(paired_later[replicates].mean(axis=1)),
        "largest_worst_variance_ratio": {name: float(valid[f"max_worst_ratio_{name}"].max())
                                         for name in ("joint", "guard")},
        "mean_worst_variance_ratio": {name: float(means[f"worst_variance_{name}"]/means.worst_variance_ht)
                                      for name in ("joint", "guard")},
        "mean_trace_price": float(means.trace_price), "mean_step": float(means.guard_step),
        "mean_projected_fraction": float(means.projected_fraction),
        "pilot_gain_retained": float((means.pilot_risk_ht-means.pilot_risk_guard)/
                                     (means.pilot_risk_ht-means.pilot_risk_joint)),
        "empirical_gain_retained": float((means.audit_sse_ht-means.audit_sse_guard)/
                                         (means.audit_sse_ht-means.audit_sse_joint)),
    }
    payload = json.dumps(output, indent=2, allow_nan=False) + "\n"
    SUMMARY.write_text(payload)
    print(payload, end="")


def test():
    sealed = json.loads(SEAL.read_text())
    lock = json.loads(locked_file("weather").read_text())
    if (sealed["sha256"] != signature() or sealed["members"] != [list(m) for m in members()]
            or lock["code_sha256"] != hash_code()):
        raise ValueError("The decoder or forecast changed after sealing")
    NOAA_DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch, members()))
    rows = []
    for key, path in zip(members(), paths):
        source = read_weather(path, *key)
        row = source.metadata
        row["exclusion_reason"] = "" if row["observed"] else "no complete eligible window"
        if row["observed"]:
            row.update(evaluate(source, lock))
        rows.append(row)
        print(row["source"], row["observed"], flush=True)
    pd.DataFrame(rows).to_csv(SOURCES, index=False)
    summarize(pd.DataFrame(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "test", "stats"))
    stage = parser.parse_args().stage
    if stage == "seal":
        seal()
    elif stage == "test":
        test()
    else:
        summarize(pd.read_csv(SOURCES, float_precision="round_trip", keep_default_na=False,
                              na_values={name: [""] for name in pd.read_csv(SOURCES, nrows=0).columns
                                         if name != "exclusion_reason"}))
