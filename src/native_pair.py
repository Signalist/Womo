"""Fixed native-channel audits whose probability transfer has a sharp variance guard."""

import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


DATA = Path("data/packet_value/native_pair")
OUT = Path("results/icml")
LOCK = Path("configs/icml/native_pair_lock.json")
URLS = {"harth": "https://archive.ics.uci.edu/static/public/779/harth.zip",
        "har70": "https://archive.ics.uci.edu/static/public/780/har70.zip"}
CHANNELS = [f"{site}_{ax}" for site in ("back", "thigh") for ax in "xyz"]
SHAPE = (6, 6)
PREFIX = 16
WIDTH = 64
OFFSETS = PREFIX - 1 + np.array([4, 8, 12, 16, 24, 32])
TRAIN = ("S006", "S008", "S009", "S010", "S012", "S013", "S014", "S015")
PILOT = tuple(f"S{i:03}" for i in range(16, 22))
HARTH_TEST = tuple(f"S{i:03}" for i in range(22, 30))
AXIS_PAIRS = tuple(product(range(3), repeat=2))
AXIS_READS = tuple([a, a+6, a+12, 3+b, 9+b, 15+b] for a, b in AXIS_PAIRS)
NATIVE_POLICIES = ("paired", "independent")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_source(cohort, download=False):
    path = DATA / f"{cohort}.zip"
    if download and not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        with urlopen(URLS[cohort], timeout=45) as res, temporary.open("wb") as f:
            for part in iter(lambda: res.read(2**20), b""):
                f.write(part)
        temporary.replace(path)
    digest = sha(path)
    if cohort == "harth" and digest != "2ab54d6b11467ddbe998dfb60355f9f1ae181b0af7a89e7c78bb7af2cf16b64a":
        raise ValueError("HARTH publisher archive checksum changed")
    return path, digest


def archive_subjects(path):
    with ZipFile(path) as archive:
        return {Path(item.filename).stem: item for item in archive.infolist()
                if item.filename.endswith(".csv")
                and (Path(item.filename).stem.isdigit() or Path(item.filename).stem[1:].isdigit())}


def read_subject(archive, item):
    with archive.open(item) as raw:
        frame = pd.read_csv(raw, usecols=["timestamp", *CHANNELS], float_precision="round_trip")
    timestamps = pd.to_datetime(frame["timestamp"], format="mixed").to_numpy(dtype="datetime64[ns]")
    timestamps = timestamps.astype(np.int64)
    if 8_000_000 <= np.median(np.diff(timestamps)) <= 12_000_000:
        frame = frame.iloc[::2]
        timestamps = timestamps[::2]
    n = len(frame) // WIDTH
    prefix = n * WIDTH
    clock = timestamps[:prefix].reshape(n, WIDTH)
    steps = np.diff(clock, axis=1)
    series = frame[CHANNELS].to_numpy(dtype=float)[:prefix].reshape(n, WIDTH, SHAPE[1])
    kept = np.isfinite(series).all(axis=(1, 2)) & ((steps >= 18_000_000) & (steps <= 22_000_000)).all(axis=1)
    if not kept.any():
        raise ValueError(f"No complete 50-Hz windows in {item.filename}")
    return make_examples(series[kept], n)


def make_examples(chunks, possible):
    known = chunks[:, :PREFIX]
    last = known[:, -1]
    deviations = known[:, -8:-1] - last[:, None, :]
    features = np.column_stack([last, deviations.reshape(len(last), 7 * SHAPE[1])])
    motion = np.mean(np.diff(known, axis=1) ** 2, axis=(1, 2)) ** .5
    target = chunks[:, OFFSETS]
    return features, motion, last, target, possible


def fit_forecasts(training):
    X, motions, anchors, targets, _ = map(list, zip(*training))
    weights = np.concatenate([np.full(len(x), 1 / (len(x) * len(X))) for x in X])
    features = np.concatenate(X)
    fmean = weights @ features
    fstd = np.sqrt(weights @ (features - fmean) ** 2)
    normalized = (features - fmean) / fstd
    Y = np.concatenate(targets) - np.concatenate(anchors)[:, None, :]
    y = Y.reshape(len(Y), -1)
    intercept = weights @ y
    weighted_x = weights[:, None] * normalized
    slope = np.linalg.solve(normalized.T @ weighted_x + .01 * np.eye(normalized.shape[1]),
                            weighted_x.T @ (y - intercept))
    return {"feature_mean": fmean.tolist(), "feature_std": fstd.tolist(),
            "intercept": intercept.tolist(), "slope": slope.tolist(),
            "motion_split": float(np.median(np.concatenate(motions)))}


def forecast(examples, model):
    features, motion, anchor, target, _ = examples
    x = (features - model["feature_mean"]) / model["feature_std"]
    persistence = np.broadcast_to(anchor[:, None, :], target.shape)
    ridge = persistence + (np.asarray(model["intercept"]) + x @ np.asarray(model["slope"])).reshape(target.shape)
    return motion >= model["motion_split"], persistence, ridge


def fit_moments(pilot, model):
    source = []
    for examples in pilot:
        split, _, predictions = forecast(examples, model)
        source.append((split, (examples[3] - predictions).reshape(len(split), -1)))
    moments = []
    for bin_high in (False, True):
        y = [residual[(positive == bin_high)] for positive, residual in source]
        y = [row for row in y if len(row)]
        average = np.mean([row.mean(axis=0) for row in y], axis=0)
        centered = [row - average for row in y]
        covariance = np.mean([(d.T @ d)/len(d) for d in centered], axis=0)
        moments.append({"anchor_correction": average.tolist(), "covariance": covariance.tolist()})
    return moments


def fit():
    src, digest = get_source("harth", download=True)
    names = archive_subjects(src)
    if set(names) != set((*TRAIN, *PILOT, *HARTH_TEST)):
        raise ValueError("HARTH subject manifest differs from the locked directory")
    with ZipFile(src) as archive:
        training = [read_subject(archive, names[i]) for i in TRAIN]
        pilot = [read_subject(archive, names[i]) for i in PILOT]
    model = fit_forecasts(training)
    moments = fit_moments(pilot, model)
    will_use_ridge = np.mean([
        dense_gap(x[3], *forecast(x, model)[1:], slice(3, 6)).mean()
        for x in pilot
    ]) > 0
    lock = {
        "harth_sha256": digest, "model": model, "moments": moments, "pilot_use_ridge": bool(will_use_ridge),
        "training_eligible_windows": {name: len(x[0]) for name, x in zip(TRAIN, training)},
        "pilot_eligible_windows": {name: len(x[0]) for name, x in zip(PILOT, pilot)},
        "code_sha256": sha(Path(__file__)),
    }
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    print("Forecast fitted on", sum(lock["training_eligible_windows"].values()),
          "windows. Joint readout moments sealed on", sum(lock["pilot_eligible_windows"].values()))


def dense_gap(values, naive, ridge, leads):
    return (((values[:, leads] - naive[:, leads]) ** 2 -
             (values[:, leads] - ridge[:, leads]) ** 2).mean(axis=(1, 2)))


def importances(variance):
    rms = np.sqrt(np.maximum(variance, 0))
    total = rms.sum(axis=1, keepdims=True)
    normalized = np.divide(rms, total, out=np.full_like(rms, 1/3), where=total > 0)
    return .99 * normalized + .01 / 3


def paired_plan(p, q, expected_products, cap=0.5):
    """Best single two-by-two move from independent selection for a fixed covariance limit."""
    default = p[:, :, None] * q[:, None, :]
    objective = expected_products / default
    best, move = np.zeros(len(p)), np.zeros_like(default)
    for (i, k), (j, l) in product(combinations(range(3), 2), repeat=2):
        derivative = objective[:, i, j] + objective[:, k, l] - objective[:, i, l] - objective[:, k, j]
        positive = derivative < 0
        feasible = np.where(positive, np.minimum(default[:, i, l], default[:, k, j]),
                            np.minimum(default[:, i, j], default[:, k, l]))
        cap_mass = cap / np.sqrt((1/p[:, i] + 1/p[:, k]) * (1/q[:, j] + 1/q[:, l]))
        size = np.minimum(feasible, cap_mass)
        improvement = size * np.abs(derivative)
        update = improvement > best
        signed = np.where(positive, size, -size)[update]
        move[update] = 0
        move[update, i, j] = signed
        move[update, k, l] = signed
        move[update, i, l] = -signed
        move[update, k, j] = -signed
        best[update] = improvement[update]
    return default, default + move


def native_setup(coefficient, covariance_a):
    tensor = covariance_a.reshape(3, 6, 3, 6)
    covariance = np.einsum("nti,tiuj,nuj->nij", coefficient, tensor, coefficient, optimize=True)
    diagonal = covariance.diagonal(axis1=1, axis2=2)
    p, q = importances(diagonal[:, :3]), importances(diagonal[:, 3:])
    independent, paired = paired_plan(p, q, covariance[:, :3, 3:])
    return p, q, independent, paired


def time_probabilities(coefficient, covariance_a):
    local = covariance_a.reshape(3, 6, 3, 6)
    weights = []
    for identifiers in (slice(0, 3), slice(3, 6)):
        features = coefficient[:, :, identifiers]
        contributions = np.column_stack([np.einsum("ni,ij,nj->n", features[:, t],
                                                   local[t, identifiers, t, identifiers], features[:, t])
                                         for t in range(3)])
        weights.append(importances(contributions))
    return weights


def decoded_targets(cov, residual_a, coefficient_a, coefficient_b, empty_a, empty_b):
    safe = cov + 1e-6 * np.trace(cov) / len(cov) * np.eye(len(cov))
    a, b, utility_a, utility_b = [], [], [], []
    for read in AXIS_READS:
        V = safe[np.ix_(read, read)]
        cov_a = coefficient_a @ safe[:18, read]
        cov_b = coefficient_b @ safe[18:, read]
        w_a = np.linalg.solve(V, cov_a.T).T
        w_b = np.linalg.solve(V, cov_b.T).T
        for weights, fitted_cov, initial, values, utility in (
                (w_a, cov_a, empty_a, a, utility_a), (w_b, cov_b, empty_b, b, utility_b)):
            values.append(initial + np.sum(weights * residual_a[:, read], axis=1))
            utility.append(np.sum(weights * fitted_cov, axis=1))
    residual_shape = (len(coefficient_a), 3, 3)
    return (np.column_stack(a).reshape(residual_shape), np.column_stack(b).reshape(residual_shape),
            np.argmax(utility_a, axis=0), np.argmax(utility_b, axis=0))


def variance(distribution, prediction, truth):
    return np.sum(distribution * (prediction - truth[:, None, None]) ** 2, axis=(1, 2))


def regret(distribution, prediction, truth):
    wrong = (prediction > 0) != (truth[:, None, None] > 0)
    return np.abs(truth) * np.sum(distribution * wrong, axis=(1, 2))


def mean_regret(prediction, truth):
    return np.where((prediction > 0) != (truth > 0), np.abs(truth), 0)


def read_scores(examples, lock):
    high, naive, ridge = forecast(examples, lock["model"])
    target = examples[3]
    truth_a = dense_gap(target, naive, ridge, slice(0, 3))
    truth_b = dense_gap(target, naive, ridge, slice(3, 6))
    result = []
    for index, high_bin in enumerate((False, True)):
        take = high == high_bin
        if not take.any():
            continue
        part = lock["moments"][index]
        covariance = np.asarray(part["covariance"])
        anchor = ridge[take] + np.asarray(part["anchor_correction"]).reshape(SHAPE)
        issued_a = dense_gap(anchor, naive[take], ridge[take], slice(0, 3))
        issued_b = dense_gap(anchor, naive[take], ridge[take], slice(3, 6))
        delta = (ridge[take] - naive[take]) * (2/18)
        d_a, d_b = delta[:, :3], delta[:, 3:]
        residual = (target[take] - anchor)[:, :3]

        # Intended probabilities follow only the forecast differences and pilot moments.
        p, q, independent, paired = native_setup(d_a, covariance[:18, :18])
        abs_error_cov = (paired-independent)/np.sqrt(independent)
        guard = np.linalg.svd(abs_error_cov, compute_uv=False)[:, 0]
        np.testing.assert_allclose(paired.sum(axis=2), p, atol=3e-15)
        np.testing.assert_allclose(paired.sum(axis=1), q, atol=3e-15)
        assert paired.min() >= -1e-15 and guard.max() <= .5+1e-13
        actual_a, actual_b = truth_a[take], truth_b[take]
        g = (d_a * residual).sum(axis=1)
        native = issued_a[:, None, None] + g[:, :3, None]/p[:, :, None] + g[:, None, 3:]/q[:, None, :]
        sse_independent = variance(independent, native, actual_a)
        sse_paired = variance(paired, native, actual_a)
        np.testing.assert_allclose((paired * native).sum(axis=(1, 2)), actual_a, atol=2e-13)
        np.testing.assert_allclose((independent * native).sum(axis=(1, 2)), actual_a, atol=2e-13)
        if np.any(np.abs(sse_independent - sse_paired) > guard*sse_independent+2e-14):
            raise ValueError("The held-out scores violated the pointwise variance guarantee")

        u, v = time_probabilities(d_a, covariance[:18, :18])
        time_dist = u[:, :, None]*v[:, None, :]
        lead_a = (d_a[:, :, :3] * residual[:, :, :3]).sum(axis=2)
        lead_b = (d_a[:, :, 3:] * residual[:, :, 3:]).sum(axis=2)
        time_estimate = issued_a[:, None, None] + (lead_a/u)[:, :, None] + (lead_b/v)[:, None, :]
        pred_a, pred_b, best_a, best_b = decoded_targets(covariance, residual.reshape(len(g), 18),
            d_a.reshape(len(g), 18), d_b.reshape(len(g), 18), issued_a, issued_b)
        rows = np.arange(len(g))
        deterministic_a = pred_a.reshape(-1, 9)[rows, best_a]
        deterministic_b = pred_b.reshape(-1, 9)[rows, best_b]
        global_ridge = np.ones(len(g)) if lock["pilot_use_ridge"] else -np.ones(len(g))
        result.append(pd.DataFrame({
            "truth_a": actual_a, "truth_b": actual_b, "guard": guard, "motion_bin": index,
            "sse_paired": sse_paired, "sse_independent": sse_independent,
            "sse_time": variance(time_dist, time_estimate, actual_a),
            "sse_conditional": (deterministic_a - actual_a)**2,
            "sse_free": (issued_a - actual_a)**2,
            "audit_paired": regret(paired, native, actual_a),
            "audit_independent": regret(independent, native, actual_a),
            "audit_time": regret(time_dist, time_estimate, actual_a),
            "audit_conditional": mean_regret(deterministic_a, actual_a),
            "audit_free": mean_regret(issued_a, actual_a),
            "later_paired": regret(paired, pred_b, actual_b),
            "later_independent": regret(independent, pred_b, actual_b),
            "later_conditional": mean_regret(deterministic_b, actual_b),
            "later_free": mean_regret(issued_b, actual_b),
            "later_global": mean_regret(global_ridge, actual_b),
            "later_paired_audit": regret(paired, native, actual_b),
            "later_independent_audit": regret(independent, native, actual_b),
        }))
    return pd.concat(result, ignore_index=True)


def summarize_subject(scores):
    metrics = [name for name in scores if name.startswith(("sse_", "audit_", "later_"))]
    pooled = scores[metrics].mean().to_dict()
    V = scores.sse_independent.to_numpy()
    pv = scores.sse_paired.to_numpy()
    nonzero = V > 1e-22
    ratios = pv[nonzero]/V[nonzero]
    return dict(**pooled, variance_worse=float(np.mean(pv > V+1e-22)),
                max_window_ratio=float(ratios.max(initial=1)),
                max_guard=float(scores.guard.max()), high_fraction=float(scores.motion_bin.mean()))


def source_readout(cohort, lock):
    path, digest = get_source(cohort, download=True)
    names = archive_subjects(path)
    subjects = HARTH_TEST if cohort == "harth" else tuple(sorted(names))
    if cohort == "har70" and len(subjects) != 18:
        raise ValueError("HAR70+ archive has a different count of participant records")
    outputs = []
    with ZipFile(path) as archive:
        for name in subjects:
            member = names[name]
            x = read_subject(archive, member)
            scores = read_scores(x, lock)
            print(cohort, name, len(scores), flush=True)
            outputs.append({"cohort": cohort, "subject": name, "archive_sha256": digest,
                            "csv_crc32": f"{member.CRC:08x}", "eligible": len(scores), "possible": x[-1],
                            **summarize_subject(scores)})
    return outputs


def stats(subjects):
    rng = np.random.default_rng(27501)
    results = {}
    for cohort, frame in subjects.groupby("cohort", sort=True):
        group_means = frame.mean(numeric_only=True)
        size = len(frame)
        x = frame[["sse_paired", "sse_independent"]].to_numpy()
        samples = x[rng.integers(size, size=(50_000, size))].mean(axis=1)
        interval = np.quantile(np.sqrt(samples[:, 0]/samples[:, 1]), (0.025, 0.975))
        results[cohort] = {"subjects": size, "eligible_windows": int(frame.eligible.sum()),
                           "possible_windows": int(frame.possible.sum()),
                           "audit_rmse": {k[4:]: float(np.sqrt(val)) for k,val in group_means.items() if k.startswith("sse_")},
                           "audit_regret": {k[6:]: val for k,val in group_means.items() if k.startswith("audit_")},
                           "later_regret": {k[6:]: val for k,val in group_means.items() if k.startswith("later_")},
                           "primary_rmse_ratio": float(np.sqrt(x[:,0].mean()/x[:,1].mean())),
                           "primary_interval": interval.tolist(),
                           "subjects_lower_audit_mse": int(np.count_nonzero(x[:,0] < x[:,1])),
                           "variance_worse_window_fraction": group_means["variance_worse"],
                           "largest_window_variance_ratio": frame.max_window_ratio.max(),
                           "largest_guard": frame.max_guard.max()}
    (OUT / "native_pair_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test", "stats"))
    args = parser.parse_args()
    if args.stage == "fit":
        fit()
    elif args.stage == "test":
        lock = json.loads(LOCK.read_text())
        if lock["code_sha256"] != sha(Path(__file__)):
            raise ValueError("Run the sealed scoring source before exposing held-out values")
        rows = [row for cohort in URLS for row in source_readout(cohort, lock)]
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / "native_pair_subjects.csv", index=False)
        stats(frame)
    else:
        stats(pd.read_csv(OUT / "native_pair_subjects.csv", dtype={"subject": str}, float_precision="round_trip"))


if __name__ == "__main__":
    main()
