"""Prospective weather comparison for noise-neutral coupling with residual slack."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_decode_data import weather_members
from joint_decode_experiment import locked_file
from native_menu import probabilities
from native_menu_weather import BASIS, FIT, MASKS, members as old_menu, scenario, sources
from native_slack import SLACK, assess_design
from ndbc_deployment import ROOT
from spectral_guard_experiment import members as old_guard


PROTOCOL = Path("configs/icml/native_slack.md")
SEAL = PROTOCOL.with_suffix(".json")
TABLE = Path("results/icml/native_slack_sites.csv")
SUMMARY = TABLE.with_name("native_slack.json")
CODES = ("zero", "tiny", "small", "primary", "large")
STATIONS = {
    "north_atlantic": ("44009", "44022", "44065", "44066"),
    "western_atlantic": ("41033", "41044", "41046", "41048"),
    "gulf_caribbean": ("42013", "42022", "42023", "42058"),
    "pacific_northwest": ("46098", "46099", "asto3", "nwpo3"),
    "california": ("46059", "46069", "cecc1", "ljac1"),
    "alaska": ("46071", "46072", "46073", "46081"),
    "great_lakes": ("45022", "45023", "45024", "sblm4"),
}


def members():
    return [(group, site, 2023) for group, stations in STATIONS.items() for site in stations]


def read_locks():
    return json.loads(FIT.read_text()), json.loads(locked_file("weather").read_text())


def signature():
    files = (PROTOCOL, FIT, locked_file("weather"), Path("src/native_slack.py"),
             Path("src/native_slack_weather.py"), Path("src/native_menu.py"),
             Path("src/native_menu_weather.py"), Path("src/joint_decode.py"),
             Path("src/joint_decode_data.py"), Path("src/ndbc_deployment.py"),
             Path("src/native_slack_check.py"))
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def seal():
    known = {path.name[:5] for path in ROOT.glob("*.gz")}
    known.update(site for _, site, _ in [*old_menu(), *old_guard()])
    for phase in ("training", "pilot", "test"):
        known.update(site for _, site, _ in weather_members(phase))
    sites = [site for _, site, _ in members()]
    if len(set(sites)) != len(sites) or set(sites) & known:
        raise ValueError(f"Previously used test IDs: {set(sites) & known}")
    with SEAL.open("x") as target:
        json.dump({"members": members(), "sha256": signature()}, target, indent=2)
        target.write("\n")


def score(record, locks):
    moment, residual, contrast, dense, anchor, exact = scenario(record, *locks)
    p = probabilities(contrast, moment)
    weights, changed, gains, upper, ok, ratio, noise_delta = assess_design(contrast, p, moment)
    all_probs = np.concatenate((p[:, None, :], changed), axis=1)
    estimated = anchor[:, None, :] + np.einsum("njio,nji->njo", weights, residual[:, MASKS])
    np.testing.assert_allclose(all_probs @ estimated, np.broadcast_to(exact[:, None, :], (len(p), 5, 2)),
                               rtol=1e-10, atol=1e-11)
    square = np.sum((estimated - exact[:, None, :])**2, axis=2)
    winner = np.argmin(estimated @ BASIS.T, axis=2)
    regret = np.take_along_axis(dense, winner, axis=1) - dense.min(axis=1)[:, None]
    mse = np.einsum("nkj,nj->k", all_probs, square) / len(p)
    reg = np.einsum("nkj,nj->k", all_probs, regret) / len(p)
    out = {"fallbacks": int((~ok).sum())}
    for j, name in enumerate(CODES):
        out.update({f"mse_{name}": mse[j], f"regret_{name}": reg[j]})
        if j:
            out.update({f"max_cap_{name}": ratio[:, j-1].max(),
                        f"max_noise_delta_{name}": np.abs(noise_delta[:, j-1]).max(),
                        f"gain_{name}": gains[:, j-1].mean(),
                        f"upper_{name}": upper[:, j-1].mean()})
    return out


def summarize(table):
    valid = table.loc[table.windows.gt(0)]
    grouped = valid.groupby("group").mean(numeric_only=True)
    pooled = grouped.mean()
    rng = np.random.default_rng(914623)
    take = rng.integers(len(grouped), size=(50_000, len(grouped)))
    out = {"scheduled_sites": len(table), "usable_sites": len(valid), "regions": len(grouped),
           "windows": int(valid.windows.sum()), "fallbacks": int(valid.fallbacks.sum()),
           "empty_sites": table.loc[table.windows.eq(0), "site"].tolist(),
           "independent_rmse": float(np.sqrt(pooled.mse_zero)),
           "independent_regret": float(pooled.regret_zero), "results": {}}
    for name, slack in zip(CODES[1:], SLACK):
        mse = grouped[[f"mse_{name}", "mse_zero"]].to_numpy()[take].mean(axis=1)
        regret = grouped[[f"regret_{name}", "regret_zero"]].to_numpy()[take].mean(axis=1)
        estimate = float(np.sqrt(pooled[f"mse_{name}"]))
        gain_bound = float(pooled[f"upper_{name}"])
        out["results"][name] = {
            "relative_cap_slack": float(slack), "rmse": estimate,
            "rmse_ratio": estimate/out["independent_rmse"],
            "rmse_ratio_interval": np.quantile(np.sqrt(mse[:, 0]/mse[:, 1]), [.025, .975]).tolist(),
            "regret": float(pooled[f"regret_{name}"]),
            "regret_difference_interval": np.quantile(regret[:, 0]-regret[:, 1], [.025, .975]).tolist(),
            "regions_improved": int((grouped[f"mse_{name}"] < grouped.mse_zero).sum()),
            "maximum_variance_ratio": float(valid[f"max_cap_{name}"].max()),
            "maximum_white_noise_difference": float(valid[f"max_noise_delta_{name}"].max()),
            "pilot_gain_fraction_of_upper": float(pooled[f"gain_{name}"]/gain_bound) if gain_bound else None,
        }
    primary = out["results"]["primary"]
    out["confirmed"] = (out["regions"] >= 6 and primary["rmse_ratio_interval"][1] < 1.
                        and primary["maximum_variance_ratio"] <= 1.01 + 5e-10
                        and primary["maximum_white_noise_difference"] < 1e-12)
    payload = json.dumps(out, indent=2, allow_nan=False) + "\n"
    SUMMARY.write_text(payload)
    print(payload, end="")


def test():
    frozen = json.loads(SEAL.read_text())
    assert frozen == {"members": list(map(list, members())), "sha256": signature()}
    locks = read_locks()
    rows = []
    for record in sources(members()):
        meta = record.metadata
        row = {"site": meta["source"], "group": meta["group"],
               "windows": meta["observed"], "sha256": meta["sha256"]}
        if row["windows"]:
            row.update(score(record, locks))
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLE, index=False)
    summarize(frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "test", "stats"))
    stage = parser.parse_args().stage
    if stage == "seal":
        seal()
    elif stage == "test":
        test()
    else:
        summarize(pd.read_csv(TABLE, float_precision="round_trip"))
