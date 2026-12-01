"""Frozen native-pressure verification on the UCI hydraulic test rig."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from joint_decode import MASKS, REGULARIZATION, conditional_updates, native_probabilities
from joint_decode_data import Record
from joint_decode_experiment import AUDIT, LATER, calibrate, expected_regret, forecast, regressor, score
from spectral_guard import error_matrix, solve


ROOT = Path("data/packet_value/hydraulic_guard")
ARCHIVE = ROOT / "hydraulic.zip"
URL = "https://archive.ics.uci.edu/static/public/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems.zip"
PROTOCOL = Path("configs/icml/hydraulic_guard.md")
SEAL = PROTOCOL.with_suffix(".json")
FIT = Path("configs/icml/hydraulic_guard_fit.json")
RESULT = Path("results/icml/hydraulic_guard.json")
TABLE = Path("results/icml/hydraulic_guard_profiles.csv")
COUNTS = (2205, 6000)
PHASE = 600 * np.arange(10)[:, None] + [60, 70, 80, 95, 110, 125, 140, 155, 170]
CHANNELS = tuple(f"PS{i}.txt" for i in range(1, 7))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature():
    return {str(p): digest(p) for p in (PROTOCOL, Path("src/hydraulic_guard.py"), Path("src/spectral_guard.py"),
            Path("src/joint_decode.py"), Path("src/joint_decode_experiment.py"), Path("src/joint_decode_data.py"))}


def write(path, value, mode="w"):
    with path.open(mode) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def seal():
    if ARCHIVE.exists() or FIT.exists():
        raise ValueError("The protocol needs to be frozen before data use")
    write(SEAL, {"archive_url": URL, "sha256": signature()}, "x")


def verify_seal():
    if json.loads(SEAL.read_text()) != {"archive_url": URL, "sha256": signature()}:
        raise ValueError("The prespecified code or archive URL changed")


def archive():
    ROOT.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        temporary = ARCHIVE.with_suffix(".part")
        with urlopen(URL, timeout=120) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target)
        with ZipFile(temporary) as z:
            members(z)
        temporary.replace(ARCHIVE)
    return ARCHIVE


def members(z):
    wanted = (*CHANNELS, "profile.txt")
    keys = {name: [n for n in z.namelist() if Path(n).name == name] for name in wanted}
    if any(len(ids) != 1 for ids in keys.values()):
        raise ValueError("Missing or ambiguous source ZIP member")
    return {name: ids[0] for name, ids in keys.items()}


def manifest(z):
    checked = members(z)
    with z.open(checked["profile.txt"]) as stream:
        profile = np.loadtxt(stream, dtype=int)
    if profile.shape != (COUNTS[0], 5) or not set(profile[:, 4]) <= {0, 1}:
        raise ValueError("Unexpected profile dimensions")
    labels = np.array([",".join(map(str, condition)) for condition in profile[:, :4]])
    names = sorted(set(labels), key=lambda row: hashlib.sha256(("hydraulic-guard-v1:"+row).encode()).hexdigest())
    n = len(names)//4
    if n < 6:
        raise ValueError("Too few test combinations")
    parts = {"test": names[:n], "pilot": names[n:2*n], "training": names[2*n:]}
    return labels, profile[:, 4], parts


def read_pressure(z, keep):
    """Only parse numeric pressure rows included in the current authorized split."""
    checked = members(z)
    readings = np.empty((np.count_nonzero(keep), *PHASE.shape, len(CHANNELS)))
    for channel, key in enumerate(CHANNELS):
        current = 0
        with z.open(checked[key]) as stream:
            for cycle, line in enumerate(stream, 1):
                if not keep[cycle-1]:
                    continue
                values = np.fromstring(line, dtype=float, sep="\t")
                if values.shape != (COUNTS[1],) or not np.isfinite(values).all():
                    raise ValueError(f"Malformed pressure row {cycle} in {key}")
                readings[current, :, :, channel] = values[PHASE]
                current += 1
        if cycle != COUNTS[0] or current != len(readings):
            raise ValueError(f"Missing pressure rows in {key}")
    return readings


def future(data):
    audit = np.column_stack((data[:, 3:6, :3].reshape(-1, 9), data[:, 3:6, 3:].reshape(-1, 9)))
    return np.column_stack((audit, data[:, 6:].reshape(-1, 18)))


def records(values, label, template):
    output = []
    for key in sorted(set(label)):
        subset = values[label == key]
        prefix = subset[:, 2]
        features = np.column_stack((prefix, (subset[:, :2] - prefix[:, None]).reshape(len(subset), 12)))
        output.append(Record({"profile": key}, features, np.broadcast_to(template, (len(subset), len(template))),
                             future(subset)))
    return output


def fit():
    verify_seal()
    path = archive()
    with ZipFile(path) as z:
        label, _, split = manifest(z)
        train = np.isin(label, split["training"])
        pilot = np.isin(label, split["pilot"])
        X, S = read_pressure(z, train), read_pressure(z, pilot)
    prefix = X[:, :, :3, :]
    parts = [prefix[label[train] == key] for key in split["training"]]
    means = np.mean([x.mean(axis=(0, 1, 2)) for x in parts], axis=0)
    scales = np.sqrt(np.mean([np.mean((x-means)**2, axis=(0, 1, 2)) for x in parts], axis=0))
    if np.any(scales <= 0):
        raise ValueError("A transducer has no training variation")
    X, S = (X-means)/scales, (S-means)/scales
    phases = []
    for i in range(PHASE.shape[0]):
        target = future(X[:, i])
        template = np.mean([target[label[train] == key].mean(axis=0) for key in split["training"]], axis=0)
        model = regressor(records(X[:, i], label[train], template))
        moments = calibrate(records(S[:, i], label[pilot], template), model)
        phases.append({"template": template.tolist(), "regressor": model, "moments": moments})
    lock = {"archive_sha256": digest(path), "archive_bytes": path.stat().st_size, "phases": phases,
            "source": URL, "codes": signature(), "split": split, "means": means.tolist(), "scales": scales.tolist(),
            "cycles": {name: int(np.isin(label, groups).sum()) for name, groups in split.items()}}
    write(FIT, lock)
    print("sealed cycles", lock["cycles"], "profiles", {k: len(v) for k, v in split.items()}, flush=True)


def evaluate(source, phase):
    pred = forecast(source, phase["regressor"])
    template, truth = source.persistence, source.future
    moment = phase["moments"]
    C = np.array(moment["covariance"])
    C_a = C[AUDIT, AUDIT]
    regularized = C_a + REGULARIZATION*np.trace(C_a)/len(C_a)*np.eye(len(C_a))
    anchor = pred + moment["center"]
    residual = (truth-anchor)[:, AUDIT]
    difference = (pred-template)/9
    contrast = difference[:, AUDIT]
    p = native_probabilities(contrast, C_a)
    baseline, joint, guard, step, _ = solve(contrast, p, C_a)
    truth_a, truth_b = [score(truth, template, pred, target) for target in (AUDIT, LATER)]
    base_a, base_b = [score(anchor, template, pred, target) for target in (AUDIT, LATER)]
    output = {"step": step}
    for key, w in (("ht", baseline), ("joint", joint), ("guard", guard)):
        estimate = base_a[:, None] + np.einsum("nki,nki->nk", w, residual[:, MASKS])
        np.testing.assert_allclose(np.sum(p*estimate, axis=1), truth_a, rtol=1e-11, atol=1e-11)
        output[f"sse_{key}"] = np.sum(p*(estimate-truth_a[:, None])**2, axis=1)
        update = moment["later_offset"] + moment["later_slope"]*estimate
        output[f"later_{key}"] = expected_regret(p, update, truth_b)
        error = error_matrix(w, contrast, p)
        H = error @ error.transpose(0, 2, 1)
        output[f"worst_{key}"] = np.linalg.eigvalsh(H)[:, -1]
        output[f"pilot_risk_{key}"] = np.einsum("nij,ij->n", H, regularized)
    d_a, d_b = np.zeros_like(difference), np.zeros_like(difference)
    d_a[:, AUDIT], d_b[:, LATER] = contrast, difference[:, LATER]
    bias_a, _ = conditional_updates(C, d_a, residual)
    bias_b, _ = conditional_updates(C, d_b, residual)
    output["sse_conditional"] = np.sum(p*(base_a[:, None]+bias_a-truth_a[:, None])**2, axis=1)
    output["later_conditional"] = expected_regret(p, base_b[:, None]+bias_b, truth_b)
    output["trace_price"] = np.einsum("nk,nki,nki->n", p, guard-baseline, guard-baseline)
    output["worst_ratio"] = np.divide(output["worst_guard"], output["worst_ht"],
                                      out=np.ones_like(step), where=output["worst_ht"] > 0)
    return output


def summarize(table, lock):
    data = table.groupby("profile", sort=True).mean(numeric_only=True)
    mean = data.mean()
    rng = np.random.default_rng(82913)
    draws = rng.integers(len(data), size=(50_000, len(data)))
    audit = data[["sse_guard", "sse_ht"]].to_numpy()[draws].mean(axis=1)
    later = (data.later_guard - data.later_ht).to_numpy()[draws].mean(axis=1)
    interval = np.quantile(np.sqrt(audit[:, 0]/audit[:, 1]), [.025,.975])
    maximum = float(table.max_worst_ratio.max())
    result = {
        "archive_sha256": lock["archive_sha256"], "cycles": lock["cycles"],
        "profiles": {name: len(keys) for name, keys in lock["split"].items()},
        "test_windows": int(table.windows.sum()), "test_stable_cycles": int(table.stable_cycles.sum()),
        "primary_ratio": float(np.sqrt(mean.sse_guard/mean.sse_ht)),
        "primary_profile_interval": interval.tolist(),
        "primary_confirmed": bool(interval[1] < 1 and maximum <= 1+5e-10),
        "profiles_improved": int(np.sum(data.sse_guard < data.sse_ht)),
        "audit_rmse": {key: float(np.sqrt(mean[f"sse_{key}"])) for key in ("ht", "joint", "guard", "conditional")},
        "later_regret": {key: float(mean[f"later_{key}"]) for key in ("ht", "joint", "guard", "conditional")},
        "later_difference_interval": np.quantile(later, [.025,.975]).tolist(),
        "maximum_guarded_worst_ratio": maximum,
        "mean_joint_worst_ratio": float(mean.worst_joint/mean.worst_ht),
        "mean_trace_price": float(mean.trace_price), "mean_step": float(mean.step),
        "pilot_gain_retained": float((mean.pilot_risk_ht-mean.pilot_risk_guard)/(mean.pilot_risk_ht-mean.pilot_risk_joint)),
    }
    write(RESULT, result)
    print(json.dumps(result, indent=2))


def test():
    verify_seal()
    lock = json.loads(FIT.read_text())
    if lock["codes"] != signature() or digest(archive()) != lock["archive_sha256"]:
        raise ValueError("The model or source changed after sealing")
    with ZipFile(ARCHIVE) as z:
        label, stable, split = manifest(z)
        if split != lock["split"]:
            raise ValueError("Source split changed after fit")
        held = np.isin(label, split["test"])
        values = (read_pressure(z, held)-lock["means"])/lock["scales"]
    profiles = sorted(split["test"])
    panels = {profile: [] for profile in profiles}
    for i, phase in enumerate(lock["phases"]):
        for source in records(values[:, i], label[held], np.asarray(phase["template"])):
            panels[source.metadata["profile"]].append(pd.DataFrame(evaluate(source, phase)))
    rows = []
    for key, blocks in panels.items():
        data = pd.concat(blocks, ignore_index=True)
        row = data.mean().drop("worst_ratio").to_dict()
        rows.append({"profile": key, "windows": len(data), "cycles": int(np.sum(label == key)),
                     "stable_cycles": int(np.sum((label == key) & (stable == 0))),
                     "max_worst_ratio": float(data.worst_ratio.max()), **row})
    output = pd.DataFrame(rows)
    output.to_csv(TABLE, index=False)
    summarize(output, lock)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "fit", "test", "stats"))
    chosen = p.parse_args().stage
    if chosen == "stats":
        summarize(pd.read_csv(TABLE, float_precision="round_trip"), json.loads(FIT.read_text()))
    else:
        {"seal": seal, "fit": fit, "test": test}[chosen]()
