"""Independent probability enumeration and cone checks for native coupling."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from joint_decode_replay import parse_weather
from native_menu import probabilities
from native_menu_replay import BASIS, MASKS, predict
from native_menu_weather import scenario, sources
from native_slack import SLACK, assess_design, geometry, ray
from native_slack_weather import CODES, TABLE, members, read_locks
from ndbc_deployment import ROOT


OUT = Path("results/icml")
COORDINATES = np.array([[1., 0.], [0., 1.], [-1., -1.]])
BASIS_LAW = np.einsum("ia,jb->ijab", COORDINATES, COORDINATES).reshape(9, 4)


def enumerate_errors(d, p):
    inclusion = np.zeros(len(d))
    for probability, mask in zip(p, MASKS):
        inclusion[mask] += probability
    weight = np.zeros((len(p), len(d), 2))
    for j, mask in enumerate(MASKS):
        weight[j, mask] = d[mask] / inclusion[mask, None]
    error = weight - d
    atoms = error @ error.transpose(0, 2, 1)
    h = np.einsum("m,mij->ij", p, atoms)
    directions = (atoms.reshape(9, -1).T @ BASIS_LAW).T.reshape(4, 18, 18)
    return error, h, directions


def primal_step(p, h, directions, covariance):
    blocks = (slice(0, 9), slice(9, 18))
    values = [np.linalg.eigvalsh(h[s, s])[-1] for s in blocks]
    i = int(values[1] > values[0])
    a, b = blocks[i], blocks[1-i]
    eig, eigvec = np.linalg.eigh(h[a, a])
    t = eig[-1]
    G = t*np.eye(9) - h[b, b]
    mixed = directions[:, a, b]
    witness = np.stack([part.T @ eigvec[:, -1] for part in mixed], axis=1)
    L = np.linalg.cholesky(G)
    w = np.linalg.solve(L, witness)
    gradient = -np.einsum("kij,ij->k", directions, covariance)
    # Least squares in its observational coordinates to avoid forming normal equations.
    dual = np.linalg.lstsq(w.T, gradient, rcond=None)[0]
    norm = np.linalg.norm(dual)
    beta = np.linalg.lstsq(w, dual, rcond=None)[0] * np.sqrt(t) / norm
    dprob = BASIS_LAW @ beta
    cross = np.einsum("k,kij->ij", beta, mixed)
    rest = np.linalg.solve(L, cross.T @ eigvec[:, :-1]) / np.sqrt(t-eig[:-1])
    curvature = np.linalg.eigvalsh(rest.T @ rest)[-1]
    limit = np.min(-p[dprob < 0]/dprob[dprob < 0])
    alpha = np.minimum(np.sqrt(SLACK/(1+SLACK*curvature)), limit*(1-1e-12))
    return np.vstack((p, p+alpha[:, None]*dprob))


def audit_site(row, station, year, locks):
    path = ROOT / f"{station}h{year}.txt.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256
    lock, old = locks
    features, past, truth, _ = parse_weather(path, year)
    full = predict(features, past, old["model"])[:, :18]
    reduced = predict(features[:, [0, 1, 2, 9, 10, 11, 12]], past, lock["reduced_model"])[:, :18]
    forecasts = np.stack((past[:, :18], reduced, full), axis=2)
    residual = truth[:, :18] - full - np.asarray(old["moments"]["center"])[:18]
    loss = np.mean((truth[:, :18, None]-forecasts)**2, axis=1)
    C = np.asarray(old["moments"]["covariance"])[:18, :18]
    contrasts = -forecasts @ BASIS / 9
    records, ratios = [], []
    for d, r, actual in zip(contrasts, residual, loss):
        p = probabilities(d[None], C)[0]
        error, h, directions = enumerate_errors(d, p)
        choices = primal_step(p, h, directions, C)
        errs = error.transpose(0, 2, 1) @ r
        ranked = np.argmin((actual @ BASIS + errs) @ BASIS.T, axis=1)
        square = (errs**2).sum(axis=1)
        records.append([choices @ square, choices @ (actual[ranked]-actual.min())])
        change = np.linalg.lstsq(BASIS_LAW, (choices[1:]-p).T, rcond=None)[0]
        loss_matrix = h + np.einsum("kl,kij->lij", change, directions)
        ratios.append(np.linalg.eigvalsh(loss_matrix)[:, -1]/np.linalg.eigvalsh(h)[-1])
    totals = np.mean(records, axis=0)
    expected = [[getattr(row, f"{stat}_{name}") for name in CODES] for stat in ("mse", "regret")]
    caps = np.max(ratios, axis=0)
    sealed_caps = np.array([getattr(row, f"max_cap_{name}") for name in CODES[1:]])
    np.testing.assert_allclose(totals, expected, atol=1e-12, rtol=1e-9)
    np.testing.assert_allclose(caps, sealed_caps, atol=5e-10, rtol=0)
    assert len(records) == row.windows
    return {"station": row.site, "windows": len(records),
            "maximum_mse_discrepancy": float(np.max(np.abs(totals[0]-expected[0]))),
            "maximum_regret_discrepancy": float(np.max(np.abs(totals[1]-expected[1]))),
            "maximum_cap_discrepancy": float(np.max(np.abs(caps-sealed_caps)))}


def replay():
    table = pd.read_csv(TABLE, float_precision="round_trip").set_index("site", drop=False)
    locks = read_locks()
    done = {}
    for region, station, year in members():
        row = table.loc[f"{station}-{year}"]
        if row.windows and region not in done:
            done[region] = audit_site(row, station, year, locks)
            if len(done) == 2:
                break
    assert len(done) == 2
    payload = json.dumps(list(done.values()), indent=2) + "\n"
    (OUT/"native_slack_replay.json").write_text(payload)
    print(payload, end="")


def oracle_case(name, d, p, covariance):
    import cvxpy as cp

    _, h, direct = enumerate_errors(d, p)
    weights, refs, effects = geometry(d[None], p[None])
    del weights
    t = np.linalg.eigvalsh(h)[-1]
    pick, gain, bound, valid = ray(p, refs[0], effects[0], covariance)
    assert valid
    results = []
    for j, slack in enumerate(SLACK):
        law = cp.Variable(4)
        matrix = sum(law[k]*direct[k]/t for k in range(4))
        objective = -np.einsum("kij,ij->k", direct, covariance)
        scale = np.linalg.norm(objective)
        problem = cp.Problem(cp.Maximize(objective@law/scale),
                             [p + BASIS_LAW @ law >= 0,
                              (1+slack)*np.eye(18) - h/t - matrix >> 0])
        problem.solve(solver=cp.CLARABEL, tol_feas=1e-9, tol_gap_abs=1e-9, tol_gap_rel=1e-9)
        assert problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
        optimum = float(problem.value*scale)
        assert gain[j] <= optimum + 1e-7*scale and optimum <= bound[j] + 1e-7*scale
        direct_gain = float(objective @ np.linalg.lstsq(BASIS_LAW, pick[j]-p, rcond=None)[0])
        np.testing.assert_allclose(direct_gain, gain[j], atol=1e-12, rtol=1e-9)
        results.append({"case": name, "relative_slack": float(slack), "status": str(problem.status),
                        "certified_ray_gain": float(gain[j]), "cone_optimal_gain": optimum,
                        "necessary_upper_bound": float(bound[j])})
    return results


def oracle():
    rng = np.random.default_rng(31798)
    d = np.zeros((18, 2))
    d[:3] = [[1., 0.], [-.5, np.sqrt(3)/2], [-.5, -np.sqrt(3)/2]]
    d[9:12, 0] = .5
    d[12:15, 1] = .5
    p = np.full(9, 1/9)
    x = rng.normal(size=(18, 18))
    covariance = x @ x.T / 18
    case = oracle_case("equilateral", d, p, covariance)
    _, h, effect = geometry(d[None], p[None])
    tiny = np.array([1e-10, 1e-8, 1e-6])
    _, gain, upper, valid = ray(p, h[0], effect[0], covariance, tiny)
    assert valid and np.min(gain/upper) > .9999
    for source in sources([("north", "44011", 2024), ("west", "41004", 2024)]):
        moment, _, contrast, *_ = scenario(source, *read_locks())
        for i in (0, 10, 30, 100):
            draw = probabilities(contrast[i:i+1], moment)[0]
            case.extend(oracle_case(f"{source.metadata['source']}-{i}", contrast[i], draw, moment))
    pd.DataFrame(case).to_csv(OUT/"native_slack_oracle.csv", index=False)
    print(f"{len(case)} cone comparisons; equilateral ray/upper at 1e-10 = {gain[0]/upper[0]:.12f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("oracle", "replay"))
    args = parser.parse_args()
    if args.stage == "oracle":
        oracle()
    else:
        replay()
