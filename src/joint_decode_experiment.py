"""Frozen dual-cohort confirmation for the unbiased fixed-mask decoder."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_decode import conditional_updates, evaluate_audit
from joint_decode_data import SOURCES


RESULTS = Path("results/icml")
COHORTS = ("weather", "motion")
AUDIT = slice(0, 18)
LATER = slice(18, None)


def hash_code():
    files = [Path(__file__).with_name(s) for s in ("joint_decode.py", "joint_decode_data.py",
                                                   "joint_decode_experiment.py")]
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def score(values, persistence, ridge, target):
    return ((values[:, target]-persistence[:, target])**2 - (values[:, target]-ridge[:, target])**2).mean(axis=1)


def selection_regret(estimated, truth):
    return np.where((estimated > 0) != (truth > 0), np.abs(truth), 0.0)


def expected_regret(probabilities, estimated, truth):
    return np.sum(probabilities * selection_regret(estimated, truth[:, None]), axis=1)


def regressor(records):
    used = [r for r in records if len(r.features)]
    weights = np.concatenate([np.full(len(r.features), 1/(len(r.features)*len(used))) for r in used])
    features = np.concatenate([source.features for source in used])
    correction = np.concatenate([source.future-source.persistence for source in used])
    mean = weights @ features
    sd = np.sqrt(weights @ (features - mean)**2)
    design = (features - mean) / sd
    intercept = weights @ correction
    design_w = weights[:, None] * design
    slope = np.linalg.solve(design.T @ design_w + .01*np.eye(design.shape[1]),
                            design_w.T @ (correction - intercept))
    return {"feature_mean": mean.tolist(), "feature_std": sd.tolist(), "intercept": intercept.tolist(),
            "slope": slope.tolist()}


def forecast(source, model):
    x = (source.features - model["feature_mean"]) / model["feature_std"]
    return source.persistence + np.asarray(model["intercept"]) + x @ np.asarray(model["slope"])


def calibrate(records, regressor):
    predictions = [(r, forecast(r, regressor)) for r in records if len(r.features)]
    residual = [source.future - ridge for source, ridge in predictions]
    center = np.mean([x.mean(axis=0) for x in residual], axis=0)
    covariance = np.mean([(x-center).T @ (x-center)/len(x) for x in residual], axis=0)
    pairs = []
    for source, ridge in predictions:
        a = score(source.future, source.persistence, ridge, AUDIT)
        b = score(source.future, source.persistence, ridge, LATER)
        pairs.append([a.mean(), b.mean(), (a*b).mean(), (a*a).mean()])
    audit, later, cross, audit_square = np.mean(pairs, axis=0)
    deployment_slope = (cross-audit*later)/(audit_square-audit**2)
    return {
        "center": center.tolist(), "covariance": covariance.tolist(),
        "later_slope": deployment_slope, "later_offset": later-audit*deployment_slope,
        "pilot_global_ridge": bool(later > 0),
    }


def locked_file(cohort):
    return Path(f"configs/icml/joint_decode_{cohort}_lock.json")


def fit(cohort):
    training = SOURCES[cohort]("training")
    pilot = SOURCES[cohort]("pilot")
    fit = regressor(training)
    moments = calibrate(pilot, fit)
    output = {"model": fit, "moments": moments, "code_sha256": hash_code(),
              "training": [s.metadata for s in training], "pilot": [s.metadata for s in pilot]}
    locked_file(cohort).write_text(json.dumps(output, indent=2) + "\n")
    print(cohort, "fit", sum(s.metadata["observed"] for s in training),
          "pilot", sum(s.metadata["observed"] for s in pilot), flush=True)


def readouts(source, lock):
    ridge = forecast(source, lock["model"])
    raw = source.future
    naive = source.persistence
    moment = lock["moments"]
    C = np.asarray(moment["covariance"])
    anchor = ridge + moment["center"]
    observed = (raw-anchor)[:, AUDIT]
    true_a, true_b = (score(raw, naive, ridge, view) for view in (AUDIT, LATER))
    base_a, base_b = (score(anchor, naive, ridge, view) for view in (AUDIT, LATER))
    contrast_a = 2*(ridge[:, AUDIT]-naive[:, AUDIT])/len(C[:18])
    probabilities, joint_raw, ht_raw, noise_price, top, top_ht, gain, reconstruction = evaluate_audit(
        contrast_a, C[:18, :18], observed)
    joint = base_a[:, None] + joint_raw
    ht = base_a[:, None] + ht_raw
    full_a = np.zeros(raw.shape)
    full_b = np.zeros(raw.shape)
    full_a[:, AUDIT] = contrast_a
    full_b[:, LATER] = 2*(ridge[:, LATER]-naive[:, LATER])/len(C[18:])
    biased_step, best_a = conditional_updates(C, full_a, observed)
    _, best_b = conditional_updates(C, full_b, observed)
    biased = base_a[:, None] + biased_step
    best_a = base_a + best_a
    best_b = base_b + best_b

    def forward(score):
        return moment["later_offset"] + moment["later_slope"] * score

    diagnostics = {
        "trace_price": float(noise_price.mean()),
        "worst_variance_joint": float(top.mean()), "worst_variance_ht": float(top_ht.mean()),
        "pilot_gain": float(gain.mean()), "max_audit_identity_error": reconstruction,
    }
    score_metrics = {}
    for name, estimate in (("joint", joint), ("ht", ht), ("conditional_mask", biased)):
        score_metrics[f"audit_sse_{name}"] = np.sum(probabilities*(estimate-true_a[:, None])**2, axis=1)
        score_metrics[f"audit_regret_{name}"] = expected_regret(probabilities, estimate, true_a)
    for name, estimate in (("conditional_best", best_a), ("free", base_a)):
        score_metrics[f"audit_sse_{name}"] = (estimate-true_a)**2
        score_metrics[f"audit_regret_{name}"] = selection_regret(estimate, true_a)
    for name, estimate in (("joint", joint), ("ht", ht)):
        score_metrics[f"later_regret_{name}"] = expected_regret(probabilities, forward(estimate), true_b)
    for name, estimate in (("conditional_best", best_b), ("free", base_b),
                           ("global", 1 if moment["pilot_global_ridge"] else -1)):
        score_metrics[f"later_regret_{name}"] = selection_regret(estimate, true_b)
    return score_metrics, diagnostics


def verify(data, cohort):
    return data.groupby("group", sort=True).mean(numeric_only=True)


def score_and_summary(cohort, sources):
    field_names = {"audit_sse_": "audit_rmse", "audit_regret_": "audit_regret", "later_regret_": "later_regret"}
    valid = sources.loc[sources.observed > 0]
    grouped = verify(valid, cohort)
    overall = grouped.mean()
    stats = {}
    for prefix, label in field_names.items():
        stats[label] = {key.removeprefix(prefix): float(np.sqrt(value) if prefix == "audit_sse_" else value)
                        for key, value in overall.items() if key.startswith(prefix)}
    rng = np.random.default_rng(80619)
    indices = rng.integers(len(grouped), size=(50_000, len(grouped)))
    p = grouped[["audit_sse_joint", "audit_sse_ht"]].to_numpy()
    l = grouped[["later_regret_joint", "later_regret_ht"]].to_numpy()
    audit = np.sqrt(p[indices, 0].mean(axis=1)/p[indices, 1].mean(axis=1))
    later = (l[indices, 0] - l[indices, 1]).mean(axis=1)
    out = {
        "cohort": cohort, "sources_scheduled": len(sources), "sources_usable": len(valid),
        "excluded_empty_sources": sources.loc[sources.observed.eq(0), "source"].tolist(),
        "groups": len(grouped), "eligible_windows": int(valid.observed.sum()), "possible_windows": int(sources.possible.sum()),
        "primary_audit_ratio": stats["audit_rmse"]["joint"]/stats["audit_rmse"]["ht"],
        "primary_audit_ratio_group_interval": np.quantile(audit, [.025,.975]).tolist(),
        "primary_by_group": np.sqrt(grouped.audit_sse_joint/grouped.audit_sse_ht).to_dict(),
        "later_difference": float(overall["later_regret_joint"] - overall["later_regret_ht"]),
        "later_difference_interval": np.quantile(later, [.025,.975]).tolist(),
        "max_design_unbiasedness_error": float(valid.max_audit_identity_error.max()),
        "worst_variance_ratio": float(overall["worst_variance_joint"]/overall["worst_variance_ht"]),
        "trace_price": float(overall["trace_price"]),
        **stats,
    }
    payload = json.dumps(out, indent=2, allow_nan=False) + "\n"
    (RESULTS / f"joint_decode_{cohort}.json").write_text(payload)
    print(payload, end="")


def test(cohort):
    lock = json.loads(locked_file(cohort).read_text())
    if lock["code_sha256"] != hash_code():
        raise ValueError("Scoring code changed after it was sealed")
    rows = []
    for source in SOURCES[cohort]("test"):
        row = source.metadata.copy()
        if source.metadata["observed"] > 0:
            scores, diagnostics = readouts(source, lock)
            row.update(**{name: float(values.mean()) for name, values in scores.items()}, **diagnostics)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / f"joint_decode_{cohort}_sources.csv", index=False)
    score_and_summary(cohort, frame)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=("fit", "test", "stats"))
    arg.add_argument("cohort", choices=COHORTS)
    args = arg.parse_args()
    if args.stage == "fit":
        fit(args.cohort)
    elif args.stage == "test":
        test(args.cohort)
    else:
        rows = pd.read_csv(RESULTS / f"joint_decode_{args.cohort}_sources.csv", float_precision="round_trip")
        score_and_summary(args.cohort, rows)


if __name__ == "__main__":
    main()
