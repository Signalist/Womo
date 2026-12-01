"""Compare certified calibration, the closed ray, and independent observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_decode_data import Record, weather_members
from joint_decode_experiment import forecast, locked_file
from native_exchange import optimize
from native_menu import error_matrix, probabilities
from native_menu_weather import BASIS, FIT, MASKS, members as menu_members, restricted, sources
from native_slack import geometry, ray
from native_slack_weather import members as slack_members
from ndbc_deployment import ROOT
from spectral_guard_experiment import members as guard_members


PROTOCOL = Path("configs/icml/native_exchange.md")
LOCK = PROTOCOL.with_suffix(".json")
OUT = Path("results/icml")
ALGORITHMS = ("independent", "ray", "certified")
SLACK = .01
STATIONS = {
    "north_atlantic": ("44029", "44030", "44032", "44033"),
    "western_atlantic": ("41052", "41053", "41056", "41037"),
    "gulf": ("42026", "42027", "42028", "42031"),
    "pacific_northwest": ("chao3", "poro3", "sbeo3", "neaw1"),
    "california": ("46092", "lndc1", "pcoc1", "pryc1"),
    "alaska": ("46077", "46078", "46085", "jnea2"),
    "great_lakes": ("45025", "45026", "45027", "wfpm4"),
}


def members():
    return [(group, site, 2025) for group, ids in STATIONS.items() for site in ids]


def station_table(domain):
    return OUT / f"native_exchange_{domain}_units.csv"


def signatures():
    files = (PROTOCOL, locked_file("weather"), FIT, Path("configs/icml/twin_native_noise_fit.json"))
    modules = ("native_exchange", "native_exchange_weather", "native_exchange_physical",
               "native_slack", "native_menu", "native_menu_weather", "joint_decode", "ndbc_deployment",
               "native_exchange_check")
    files += tuple(Path("src") / f"{name}.py" for name in modules)
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def model_pair(record, lock, full, reduce_record):
    limited = forecast(reduce_record(record), lock["reduced_model"])
    ridge = forecast(record, full["model"])
    return np.stack([record.persistence, limited, ridge], axis=2)


def slices(truth, forecasts, full):
    center = np.asarray(full["moments"]["center"])
    covariance = np.asarray(full["moments"]["covariance"])
    anchor = forecasts[:, :, 2]+center
    # Forecast errors are evaluated in the native standardized readout units.
    return covariance, ((truth[:, :, None]-forecasts)**2), ((anchor[:, :, None]-forecasts)**2), truth-anchor


def mean_gaps(squared):
    return squared[:, :18].mean(axis=1) @ BASIS, squared[:, 18:].mean(axis=1) @ BASIS


def fit_mapping(observations):
    parts = [[mean_gaps(real), mean_gaps(anchor)] for _, real, anchor, _ in observations if len(real)]
    audit, later, weights = [], [], []
    for (a, b), (_, b0) in parts:
        audit.append(np.column_stack((np.ones(len(a)), a)))
        later.append(b-b0)
        weights.append(np.full(len(a), 1/(len(a)*len(parts))))
    x, y, w = map(np.concatenate, (audit, later, weights))
    return np.linalg.solve((x.T*w) @ x + np.diag([0., 1e-6, 1e-6]), (x.T*w) @ y).tolist()


def verify_allocation(d, p, C):
    weights, h, cross = geometry(d, p)
    trial = [optimize(draw, base, interaction, C, SLACK)
             for draw, base, interaction in zip(p, h, cross)]
    exact, lower, upper, iterations = map(np.asarray, zip(*trial))
    path = [ray(draw, base, interaction, C, np.array([SLACK]))
            for draw, base, interaction in zip(p, h, cross)]
    via_ray = np.stack([entry[0][0] for entry in path])
    ray_lower = np.array([entry[1][0] for entry in path])
    assert np.all(upper + 2e-10*np.maximum(upper, 1e-15) >= ray_lower)
    base = np.linalg.eigvalsh(h)[:, -1]
    ratio = np.ones(len(base))
    np.divide(np.linalg.norm(error_matrix(weights, d, exact), ord=2, axis=(1, 2))**2,
              base, where=base>0, out=ratio)
    np.testing.assert_array_less(ratio, 1+SLACK+5e-10)
    for axis in (1, 2):
        np.testing.assert_allclose(exact.reshape(-1, 3, 3).sum(axis=axis),
                                   p.reshape(-1, 3, 3).sum(axis=axis), atol=1e-12, rtol=0.)
    if np.min(exact) < -1e-13:
        raise ValueError("Negative probability")
    coeff = np.sum(weights**2, axis=(2, 3))
    noise_delta = np.max(np.abs(np.sum(coeff*(p-exact), axis=1)))
    assert noise_delta < 1e-12
    diag = {"mean_pilot_ray_gain": float(ray_lower.mean()),
            "mean_pilot_lower_bound": float(lower.mean()), "mean_pilot_upper_bound": float(upper.mean()),
            "maximum_relative_gap": float(np.divide(upper-lower, upper, out=np.zeros(len(base)),
                                                     where=upper>0).max()),
            "average_lp_iterations": float(iterations.mean()), "maximum_lp_iterations": int(iterations.max()),
            "maximum_variance_ratio": float(ratio.max()), "maximum_white_noise_difference": float(noise_delta)}
    return weights, (p, via_ray, exact), diag


def evaluate(truth, forecasts, full, mapping):
    covariance, real, anchor, residual = slices(truth, forecasts, full)
    d = -forecasts[:, :18] @ BASIS / 9
    audit, later = mean_gaps(real)
    a0, b0 = mean_gaps(anchor)
    a_loss, b_loss = real[:, :18].mean(axis=1), real[:, 18:].mean(axis=1)
    p = probabilities(d, covariance[:18, :18])
    weights, laws, diagnostics = verify_allocation(d, p, covariance[:18, :18])
    scored = a0[:, None, :] + np.einsum("njio,nji->njo", weights, residual[:, MASKS])
    later_scores = b0[:, None] + mapping[0] + scored @ np.asarray(mapping[1:])
    measured = []
    for mask in MASKS:
        L = covariance[np.ix_(mask, mask)] + 1e-6*np.trace(covariance)/len(covariance)*np.eye(len(mask))
        target = covariance[np.ix_(mask, np.arange(18, len(covariance)))] @ (-2 * forecasts[:, 18:] @ BASIS / (len(covariance)-18))
        measured.append(b0 + np.einsum("ni,nio->no", residual[:, mask], np.linalg.solve(L, target)))
    direct = np.stack(measured, axis=1)

    def regret(cost, z):
        chosen = np.argmin(z @ BASIS.T, axis=2)
        return np.take_along_axis(cost, chosen, axis=1) - cost.min(axis=1)[:, None]

    immediate = regret(a_loss, scored)
    future = regret(b_loss, later_scores)
    direct_regret = regret(b_loss, direct)
    square = ((scored-audit[:, None])**2).sum(axis=2)
    for label, law in zip(ALGORITHMS, laws):
        np.testing.assert_allclose((law[:, None] @ scored)[:, 0], audit, rtol=1e-10, atol=1e-11)
        for name, metric in (("mse", square), ("regret", immediate), ("later", future),
                             ("direct_later", direct_regret)):
            diagnostics[f"{name}_{label}"] = float(np.mean((law*metric).sum(axis=1)))
    return diagnostics


def weather_unit(job):
    record, reduced, original, mapping = job
    meta = record.metadata
    row = {"source": meta["source"], "group": meta["group"],
           "windows": meta["observed"], "sha256": meta["sha256"]}
    if row["windows"]:
        forecasts = model_pair(record, reduced, original, restricted)
        row.update(evaluate(record.future, forecasts, original, mapping))
    return row


def seal():
    previous = {path.name[:5] for path in ROOT.glob("*.gz")}
    previous.update(s for _, s, _ in [*menu_members(), *slack_members(), *guard_members()])
    for phase in ("training", "pilot", "test"):
        previous.update(s for _, s, _ in weather_members(phase))
    assert not previous.intersection(site for _, site, _ in members())
    reduced, original = json.loads(FIT.read_text()), json.loads(locked_file("weather").read_text())
    weather = sources(list(weather_members("pilot")))
    pairs = [slices(r.future, model_pair(r, reduced, original, restricted), original) for r in weather if len(r.future)]
    with LOCK.open("x") as stream:
        json.dump({"signature": signatures(), "members": members(), "later_mapping": fit_mapping(pairs)},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


def summarize(frame, domain):
    valid = frame[frame.windows > 0]
    nested = valid.groupby(["group", "board"]).mean(numeric_only=True) if domain == "physical" else valid
    group = nested.groupby("group").mean(numeric_only=True)
    overall = group.mean()
    rng = np.random.default_rng(231388)
    sample = rng.integers(len(group), size=(50_000, len(group)))
    metric_names = ("mse", "regret", "later", "direct_later")
    rmse, regret, later, direct = [{name: float(overall[f"{metric}_{name}"]) for name in ALGORITHMS}
                                   for metric in metric_names]
    rmse = {key: float(np.sqrt(value)) for key, value in rmse.items()}
    out = {"tested_units": len(frame), "usable_units": len(valid), "groups": len(group),
           "windows": int(valid.windows.sum()), "rmse": rmse, "same_window_regret": regret,
           "later_regret_using_audit": later, "later_regret_direct": direct, "comparisons": {}}
    for against in ("independent", "ray"):
        mse = group[["mse_certified", f"mse_{against}"]].to_numpy()[sample].mean(axis=1)
        choices = {}
        for metric in ("regret", "later", "direct_later"):
            diff = (group[f"{metric}_certified"]-group[f"{metric}_{against}"]).to_numpy()[sample].mean(axis=1)
            choices[f"{metric}_difference_interval"] = np.quantile(diff, [.025, .975]).tolist()
        out["comparisons"][against] = {
            "rmse_ratio": rmse["certified"]/rmse[against],
            "rmse_ratio_interval": np.quantile(np.sqrt(mse[:, 0]/mse[:, 1]), [.025, .975]).tolist(),
            "groups_improved": int((group.mse_certified < group[f"mse_{against}"]).sum()), **choices}
    out.update({
        "maximum_variance_ratio": float(valid.maximum_variance_ratio.max()),
        "maximum_white_noise_difference": float(valid.maximum_white_noise_difference.max()),
        "maximum_relative_pilot_gap": float(valid.maximum_relative_gap.max()),
        "maximum_lp_iterations": int(valid.maximum_lp_iterations.max()),
        "mean_lp_iterations": float(overall.average_lp_iterations),
        "normalized_pilot_certificate_gap": float(1-overall.mean_pilot_lower_bound/overall.mean_pilot_upper_bound),
        "ray_fraction_of_certified_pilot_gain": float(overall.mean_pilot_ray_gain/overall.mean_pilot_lower_bound)})
    payload = json.dumps(out, indent=2, allow_nan=False)+"\n"
    (OUT / f"native_exchange_{domain}.json").write_text(payload)
    print(payload, end="")


def test():
    lock = json.loads(LOCK.read_text())
    assert lock["signature"] == signatures() and lock["members"] == list(map(list, members()))
    base, original = json.loads(FIT.read_text()), json.loads(locked_file("weather").read_text())
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(weather_unit,
                             [(r, base, original, lock["later_mapping"]) for r in sources(members())]))
    frame = pd.DataFrame(rows)
    frame.to_csv(station_table("weather"), index=False)
    summarize(frame, "weather")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "test", "stats", "physical-stats"))
    stage = parser.parse_args().stage
    if stage == "seal":
        seal()
    elif stage == "test":
        test()
    else:
        domain = "physical" if stage == "physical-stats" else "weather"
        summarize(pd.read_csv(station_table(domain), float_precision="round_trip"), domain)
