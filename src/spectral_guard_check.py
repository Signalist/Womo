"""Reparse weather and verify the guarded decoder with primal solves and bisection."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_decode_data import NOAA_DATA
from joint_decode_experiment import locked_file
from joint_decode_replay import parse_weather, weighted_primal
from spectral_guard_experiment import RESULTS, SOURCES, members


MASKS = np.array([[a, a+3, a+6, 9+b, 12+b, 15+b] for a in range(3) for b in range(3)])


def read_episodes(path, year, lock):
    features, persistence, truth, _ = parse_weather(path, year)
    fit = lock["model"]
    ridge = persistence + ((features-fit["feature_mean"])/fit["feature_std"]) @ fit["slope"] + fit["intercept"]
    anchor = ridge + lock["moments"]["center"]
    truth, persistence, ridge, anchor = (a[:, :18] for a in (truth, persistence, ridge, anchor))
    true_gap = np.mean((truth-persistence)**2-(truth-ridge)**2, axis=1)
    anchor_gap = np.mean((anchor-persistence)**2-(anchor-ridge)**2, axis=1)
    return (ridge-persistence)/9, truth-anchor, true_gap, anchor_gap


def probabilities(d, covariance):
    axis_ids = MASKS[[0, 3, 6], :3], MASKS[:3, 3:]
    axes = []
    for ids in axis_ids:
        rms = np.array([np.sqrt(d[i] @ covariance[np.ix_(i, i)] @ d[i]) for i in ids])
        axes.append(.99*rms/rms.sum() + .01/3 if rms.sum() else np.full(3, 1/3))
    return np.outer(*axes).ravel()


def geometry(d, p, covariance, grouped=False):
    count, width = MASKS.shape
    incidence = np.zeros((len(d), count))
    for j, mask in enumerate(MASKS):
        incidence[mask, j] = 1
    ht = d[MASKS]/(incidence@p)[MASKS]
    rawbase = np.broadcast_to(-d[:, None], incidence.shape).copy()
    inverse_metric = []
    metric = []
    for j, mask in enumerate(MASKS):
        rawbase[mask, j] += ht[j]
        C_j = covariance[np.ix_(mask, mask)]
        L = np.linalg.cholesky(C_j).T
        inverse_metric.append(np.linalg.inv(L))
        metric.append(L)
    base = rawbase*np.sqrt(p)
    joint = weighted_primal(d, p, covariance, MASKS)
    target = (np.einsum("mij,mj->mi", metric, joint-ht)*np.sqrt(p)[:, None]).ravel()
    H = base@base.T
    if grouped:
        # Build a basis without numerical leakage into the other independent group.
        blocks = (slice(0, 9), slice(9, 18))
        eigenvectors = np.zeros_like(H)
        values = np.empty(len(d))
        for group in blocks:
            values[group], eigenvectors[group, group] = np.linalg.eigh(H[group, group])
        indices = np.argsort(values)
        values, eigenvectors = values[indices], eigenvectors[:, indices]
    else:
        values, eigenvectors = np.linalg.eigh(H)
    top = values[-1]
    saturated = (top-values <= 1e-10*top)
    V, U = eigenvectors[:, saturated], eigenvectors[:, ~saturated]

    # A primal coordinate system for perturbations of the probability-weighted error matrix.
    responses = []
    for j, mask in enumerate(MASKS):
        for column in np.asarray(inverse_metric[j]).T:
            perturbation = np.zeros_like(base)
            perturbation[mask, j] = column
            responses.append(perturbation)
    response = np.stack(responses)
    constraints = np.vstack([(response@np.sqrt(p)).T,
                             (V.T@response).reshape(count*width, -1).T,
                             (response@(base.T@V)/np.sqrt(top)).reshape(count*width, -1).T])
    row_norm = np.linalg.norm(constraints, axis=1)
    keep = row_norm > 1e-13*row_norm.max()
    _, singular, right = np.linalg.svd(constraints[keep]/row_norm[keep, None], full_matrices=True)
    directions = right[np.sum(singular > 1e-11*singular[0]):].T
    return ht, base, top, U, directions, response, target


def bisect(base, top, U, delta):
    a, b = U.T@base, U.T@delta

    def feasible(alpha):
        return np.linalg.norm(a+alpha*b, ord=2)**2 <= top

    if feasible(1.):
        return 1.
    lo, hi = 0., 1.
    for _ in range(52):
        step = (lo+hi)/2
        if feasible(step):
            lo = step
        else:
            hi = step
    return lo


def verify_archive(path, year, lock, row):
    contrasts, residuals, truth, anchors = read_episodes(path, year, lock)
    C = np.asarray(lock["moments"]["covariance"])[:18, :18]
    covariance = C + .05*np.trace(C)/len(C)*np.eye(len(C))
    records, max_unbiased, max_ratio = [], 0., 0.
    for d, residual, true_gap, anchor in zip(contrasts, residuals, truth, anchors):
        p = probabilities(d, C)
        _, base, top, U, Z, response, target = geometry(d, p, covariance)
        correction = np.einsum("n,nij->ij", Z@(Z.T@target), response)
        step = bisect(base, top, U, correction)
        guarded = base + step*correction
        lottery = np.vstack([base.T@residual, guarded.T@residual])
        direct = anchor + d@residual + lottery/np.sqrt(p)
        np.testing.assert_allclose(direct@p, true_gap, atol=1e-12, rtol=1e-12)
        records.append(((direct-true_gap)**2)@p)
        max_unbiased = max(max_unbiased, float(np.max(np.abs(guarded@np.sqrt(p)))))
        max_ratio = max(max_ratio, float(np.linalg.norm(guarded, ord=2)**2/top))
    average = np.mean(records, axis=0)
    error = np.max(np.abs(average - [row.audit_sse_ht, row.audit_sse_guard]))
    np.testing.assert_allclose(average, [row.audit_sse_ht, row.audit_sse_guard], atol=1e-12, rtol=1e-10)
    assert len(records) == row.observed and max_unbiased < 1e-11 and max_ratio < 1.0000000005
    return {"source": row.source, "windows": len(records), "maximum_mse_discrepancy": float(error),
            "maximum_coefficient_bias": max_unbiased, "maximum_variance_ratio": max_ratio}


def oracle_case(cp, d, p, covariance, name):
    _, base, top, U, Z, response, target = geometry(d, p, covariance)
    projected = Z@(Z.T@target)
    delta = np.einsum("n,nij->ij", projected, response)
    step = bisect(base, top, U, delta)
    guard = step*projected
    a = U.T@base/np.sqrt(top)
    transform = (U.T@response).reshape(len(response), -1).T@Z/np.sqrt(top)
    x = cp.Variable(Z.shape[1])
    effect = cp.reshape(transform@x, a.shape, order="C")
    relative = np.linalg.norm(target)
    objective = cp.sum_squares((Z@x-target)/relative)
    model = cp.Problem(cp.Minimize(objective), [cp.norm(a+effect, 2) <= 1])
    model.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_feas=1e-9, tol_gap_rel=1e-9)
    guard_share = 1 - np.linalg.norm(guard-target)**2/relative**2
    oracle_share = 1 - model.value
    realized = base + np.einsum("n,nij->ij", Z@x.value, response)
    ratio = np.linalg.norm(realized, ord=2)**2/top
    assert model.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
    assert ratio <= 1+5e-7 and oracle_share >= guard_share - 5e-7
    return {"case": name, "cone_status": model.status, "max_variance_ratio": float(ratio),
            "closed_form_step": float(step), "guard_gain_fraction": float(guard_share),
            "oracle_gain_fraction": float(oracle_share),
            "guard_fraction_of_oracle": float(guard_share/oracle_share)}


def archives():
    rows = pd.read_csv(SOURCES)
    by_name = {f"{station}-{year}": (NOAA_DATA / f"{station}h{year}.txt.gz", year)
               for _, station, year in members()}
    # Use the first eligible site in each of the first two nonempty regions.
    chosen = rows.loc[rows.observed.gt(0)].drop_duplicates("group").iloc[:2]
    return [(row, *by_name[row.source]) for row in chosen.itertuples(index=False)]


def verify():
    lock = json.loads(locked_file("weather").read_text())
    output = [verify_archive(path, year, lock, row) for row, path, year in archives()]
    (RESULTS / "spectral_guard_replay.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


def oracles():
    import cvxpy as cp

    lock = json.loads(locked_file("weather").read_text())
    raw = np.asarray(lock["moments"]["covariance"])[:18, :18]
    C = raw + .05*np.trace(raw)/len(raw)*np.eye(len(raw))
    report = []
    for row, path, year in archives():
        contrasts, _, _, _ = read_episodes(path, year, lock)
        for index in np.linspace(0, len(contrasts)-1, 6, dtype=int):
            d = contrasts[index]
            report.append(oracle_case(cp, d, probabilities(d, raw), C, f"{row.source}-{index}"))
    random = np.random.default_rng(67403)
    for case in range(12):
        X = random.normal(size=(18, 18))
        C = .2*np.eye(18) + X.T@X/18
        p = np.outer(*random.dirichlet([2, 2, 2], 2)).ravel()
        d = random.normal(size=18)
        report.append(oracle_case(cp, d, p, C, f"synthetic-{case}"))
    pd.DataFrame(report).to_csv(RESULTS / "spectral_guard_oracle.csv", index=False)
    print(pd.DataFrame(report).to_string(index=False))


def marginal_design():
    """Retrospective comparison using the globally minimax native marginals."""
    from joint_decode import inverse_probability_weights, native_probabilities
    from spectral_guard import error_matrix, solve

    lock = json.loads(locked_file("weather").read_text())
    C = np.asarray(lock["moments"]["covariance"])[:18, :18]
    rows = []
    for group, site, year in members():
        d, r, _, _ = read_episodes(NOAA_DATA/f"{site}h{year}.txt.gz", year, lock)
        power = (d.reshape(-1, 2, 3, 3)**2).sum(axis=2)
        assert np.all(power > 0)
        total = power.sum(axis=2)
        dominant = power.argmax(axis=2)
        high = power.max(axis=2)
        tail = total-high
        high_probability = np.sqrt(high)/(np.sqrt(high)+np.sqrt(tail))
        skewed = np.where(np.arange(3) == dominant[:, :, None], high_probability[:, :, None],
                          (1-high_probability[:, :, None])*power/tail[:, :, None])
        marginal = np.where((high > tail)[:, :, None], skewed, power/total[:, :, None])
        p = (marginal[:, 0, :, None]*marginal[:, 1, None, :]).reshape(-1, 9)
        old = native_probabilities(d, C)
        ht, _, guard, _, _ = solve(d, p, C)
        theory = np.where(high > tail, 2*np.sqrt(high*tail), total).max(axis=1)
        row = {"group": group}
        for name, law, w in (("pilot_ht", old, inverse_probability_weights(d, old)),
                             ("minimax_ht", p, ht), ("minimax_guard", p, guard)):
            error = error_matrix(w, d, law)
            worst = np.linalg.eigvalsh(error@error.transpose(0, 2, 1))[:, -1]
            if name.startswith("minimax"):
                np.testing.assert_allclose(worst, theory, rtol=1e-10, atol=1e-13)
            row[f"{name}_sse"] = np.sum((error.transpose(0, 2, 1)@r[:, :, None])**2, axis=1).mean()
            row[f"{name}_worst"] = worst.mean()
        rows.append(row)
    means = pd.DataFrame(rows).groupby("group").mean(numeric_only=True).mean()
    out = {"exploratory": True, "stations": len(rows)}
    for name in ("pilot_ht", "minimax_ht", "minimax_guard"):
        out[name] = {"audit_rmse": float(np.sqrt(means[f"{name}_sse"])),
                     "average_worst_variance": float(means[f"{name}_worst"])}
    payload = json.dumps(out, indent=2) + "\n"
    (RESULTS/"spectral_guard_marginals.json").write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "oracle", "design"))
    stage = parser.parse_args().stage
    if stage == "replay":
        verify()
    elif stage == "oracle":
        oracles()
    else:
        marginal_design()
