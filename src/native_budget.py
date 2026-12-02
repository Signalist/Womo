"""Exact pilot allocation for independent, variable native read budgets."""
from itertools import combinations_with_replacement, permutations, product as cartesian
import csv
import json
from math import factorial
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, linprog, minimize
from scipy.sparse import csr_matrix

from joint_decode import MASKS, fit_fixed_decoder
from native_exchange import optimize
from native_menu import error_matrix
from native_product import energies, mean_geometry, product
from native_sciospec import BASIS, forecast, read_member, residual_moment
from native_sciospec_source import LOCK, STEADY_LOCK

OUT = Path("results/icml")
FLOOR = 1/300
CHANNELS = np.tile(np.arange(3), 3)
OMISSION_VERTICES = np.asarray(list(permutations([1-FLOOR, FLOOR, 0.])))
SAMPLE_COUNTS = np.arange(1., 4.) * 3


def local_pieces(moment):
    pieces = np.zeros((3, 9, 9))
    for missing in range(3):
        included = CHANNELS != missing
        ids = np.ix_(included, included)
        pieces[missing][ids] = np.linalg.inv(moment[ids])
    return pieces


def two_trace(d, moment, pieces):
    """Solve the convex matrix-fractional design and certify its objective."""
    norm = float(np.sum(d * (moment @ d)))
    if norm == 0:
        return np.full(3, 1/3), np.zeros_like(pieces @ d), 0., 0.

    def objective(q):
        information = np.einsum("s,sij->ij", q, pieces)
        potential = np.linalg.solve(information, d)
        gradient = -np.einsum("ik,sij,jk->s", potential, pieces, potential)
        return np.sum(d * potential)/norm, gradient/norm

    result = minimize(objective, np.full(3, 1/3), jac=True, method="SLSQP",
                      bounds=[(0., 1-FLOOR)]*3,
                      constraints={"type": "eq", "fun": lambda q: q.sum()-1,
                                   "jac": lambda q: np.ones(3)},
                      options={"ftol": 1e-13, "maxiter": 100})
    q = np.maximum(result.x, 0.)
    q /= q.sum()
    if q.max() > 1-FLOOR:
        shrink = (1-FLOOR - 1/3)/(q.max()-1/3)
        q = 1/3 + shrink*(q - 1/3)
    for _ in range(24):
        _, gradient = objective(q)
        vertex = OMISSION_VERTICES[np.argmin(OMISSION_VERTICES @ gradient)]
        direction = vertex - q
        gap = -gradient @ direction
        if gap <= 3e-7:
            break

        def derivative(step):
            return objective(q + step*direction)[1] @ direction

        step = 1. if derivative(1.) <= 0 else brentq(derivative, 0., 1., xtol=1e-13)
        q += step*direction
    value, gradient = objective(q)
    gap = float(q @ gradient - np.min(OMISSION_VERTICES @ gradient))
    if gap > 3e-6:
        raise ArithmeticError(f"Two-trace convex optimality gap {gap:.3g}.")
    potential = np.linalg.solve(np.einsum("s,sij->ij", q, pieces), d)
    decoder = pieces @ potential
    np.testing.assert_allclose(np.einsum("s,sij->ij", q, decoder), d, rtol=2e-10, atol=2e-11)
    np.testing.assert_array_less(-1e-12, q)
    if np.max(decoder[(np.arange(3)[:, None] == CHANNELS)]) != 0 or np.max(q) > 1-FLOOR+1e-12:
        raise ArithmeticError("Illegal two-trace decoder support or quota.")
    return q, decoder, max(0., norm*(value-1)), gap


def trace_budget(d, r, moment, probabilities, target, original, unpenalized, noise, cap):
    """Least white-noise cost at a fixed product law, without a residual guard."""
    margin = 1e-11 * np.maximum(1., original)
    feasible = unpenalized <= target - margin
    matched = original <= target + margin
    active = feasible & ~matched
    buffers = {key: np.full(len(d), np.nan) for key in ("relative_noise_price", "primal_dual_gap",
                                                         "cap_ratio", "test")}
    buffers["relative_noise_price"][matched] = 0.
    if not np.any(active):
        return feasible | matched, active, buffers

    p, coefficients = probabilities[active], d[active]
    eig, basis = np.linalg.eigh(np.stack([moment[np.ix_(ids, ids)] for ids in MASKS]))
    gamma = np.trace(moment)/len(moment)
    low, high = np.zeros(len(p)), np.ones(len(p))

    def state(x):
        blocks = np.zeros((len(x), len(MASKS), 6, 6))
        information = np.zeros((len(x), 18, 18))
        for j, ids in enumerate(MASKS):
            eigenvalue = (1-x[:, None])*eig[j] + x[:, None]*gamma
            blocks[:, j] = (basis[j]/eigenvalue[:, None, :]) @ basis[j].T
            information[:, ids[:, None], ids] += p[:, j, None, None]*blocks[:, j]
        potential = np.linalg.solve(information, coefficients)
        w = blocks @ potential[:, MASKS]
        errors = error_matrix(w, coefficients, p)
        covariance = errors @ errors.transpose(0, 2, 1)
        risk = np.einsum("ij,nji->n", moment, covariance)
        white = np.einsum("ns,nsio,nsio->n", p, w, w)
        return risk, white, errors

    for _ in range(36):
        midpoint = (low+high)/2
        risk, _, _ = state(midpoint)
        okay = risk <= target[active]
        low = np.where(okay, midpoint, low)
        high = np.where(okay, high, midpoint)
    risk, white, errors = state(low)
    lam = gamma * low/(1-low)
    dual = white + (risk-target[active])/lam
    buffer_ratio = (white-dual)/noise[active]
    np.testing.assert_array_less(np.abs(risk-target[active]), 1e-8)
    np.testing.assert_array_less(buffer_ratio, 2e-7)
    np.testing.assert_array_less(-1e-9, white/noise[active] - 1)
    buffers["relative_noise_price"][active] = white/noise[active] - 1
    buffers["primal_dual_gap"][active] = buffer_ratio
    buffers["cap_ratio"][active] = np.linalg.norm(errors, ord=2, axis=(1, 2))**2/cap[active]
    buffers["test"][active] = np.linalg.norm(errors.transpose(0, 2, 1) @ r[active, :, None], axis=(1, 2))**2
    return feasible | matched, active, buffers


def catalog(data, scale, moment, diagnose=False):
    forecasted, anchor = forecast(data, scale, "steady")
    d = -2*(forecasted @ BASIS)/18
    r = data[:, 4:].reshape(-1, 18)/scale - anchor
    p, marginal = product(energies(d, moment))
    weights, ref, cross, cap, noise, pilot = mean_geometry(d, moment, p)
    chosen = [optimize(pi, h, c, moment, .01) for pi, h, c in zip(p, ref, cross)]
    coupled, reduction = [np.asarray([row[i] for row in chosen]) for i in (0, 1)]
    exact = error_matrix(weights, d, coupled)
    coupled_mse = np.linalg.norm(exact.transpose(0, 2, 1) @ r[:, :, None], axis=(1, 2))**2

    joint = np.stack([fit_fixed_decoder(d[:, :, i], p, moment) for i in range(2)], axis=-1)
    joint_error = error_matrix(joint, d, p)
    joint_mse = np.linalg.norm(joint_error.transpose(0, 2, 1) @ r[:, :, None], axis=(1, 2))**2
    joint_cap = np.linalg.norm(joint_error, ord=2, axis=(1, 2))**2
    joint_noise = np.einsum("ns,nsjo,nsjo->n", p, joint, joint)
    joint_cov = joint_error @ joint_error.transpose(0, 2, 1)
    joint_pilot = np.einsum("ij,nji->n", moment, joint_cov)
    np.testing.assert_array_less(joint_pilot, pilot + 1e-10)

    n = len(d)
    model = np.zeros((n, 2, 3))
    test = np.zeros_like(model)
    cap2 = np.zeros((n, 2))
    noise2 = np.zeros_like(cap2)
    gaps = []
    for g in (0, 1):
        group = slice(9*g, 9*(g+1))
        metric = moment[group, group]
        pieces = local_pieces(metric)
        ds = d[:, group]
        rs = r[:, group]
        group_policy = marginal[:, g]
        dense = np.where(np.arange(3)[None, :, None, None] == CHANNELS[None, None, :, None],
                         ds[:, None] / group_policy[:, :, None, None], 0.)
        error = dense - ds[:, None]
        cov = np.einsum("ns,nsiu,nsju->nij", group_policy, error, error)
        model[:, g, 0] = np.einsum("ij,nji->n", metric, cov)
        test[:, g, 0] = np.einsum("ni,nij,nj->n", rs, cov, rs)
        for j, (coefficients, residual) in enumerate(zip(ds, rs)):
            q, decoder, risk, gap = two_trace(coefficients, metric, pieces)
            gaps.append(gap)
            error = decoder - coefficients
            covariance = np.einsum("s,siu,sju->ij", q, error, error)
            direct_risk = np.sum(covariance*metric)
            np.testing.assert_allclose(risk, direct_risk, rtol=1e-8, atol=2e-12)
            model[j, g, 1] = direct_risk
            direct_error = np.sum(q * np.sum((residual @ error)**2, axis=1))
            test[j, g, 1] = residual @ covariance @ residual
            np.testing.assert_allclose(test[j, g, 1], direct_error, rtol=1e-9, atol=2e-12)
            cap2[j, g] = np.linalg.eigvalsh(covariance)[-1]
            noise2[j, g] = np.einsum("s,siu,siu->", q, decoder, decoder)
    np.testing.assert_allclose(model[:, :, 0].sum(axis=1), pilot, rtol=1e-9, atol=2e-12)
    result = {"model": model.reshape(-1, 3), "test": test.reshape(-1, 3), "coupled": coupled_mse,
              "coupled_model": pilot - reduction, "cap": cap, "noise": noise, "two_cap": cap2,
              "two_noise": noise2, "joint": joint_mse, "joint_pilot": joint_pilot,
              "joint_cap": joint_cap, "joint_noise": joint_noise, "gap": max(gaps)}
    if diagnose:
        result["trace_budget"] = trace_budget(
            d, r, moment, p, pilot-reduction, pilot, joint_pilot, noise, cap)
    return result


def events(cat):
    model, test = cat["model"], cat["test"]
    one, two = model[:, 0], model[:, 1]
    middle = two < one/2
    start = np.where(middle, (one - two)/3, one/6)
    final = two[middle]/3
    start_cost = np.where(middle, 3., 6.)
    picked = np.where(middle, test[:, 1], 0.)
    prices = np.r_[start, final]
    delta_cost = np.r_[start_cost, np.full(len(final), 3.)]
    delta_model = -np.r_[start*start_cost, final*3.]
    delta_test = np.r_[picked-test[:, 0], -test[middle, 1]]
    return prices, np.stack([delta_cost, delta_model, delta_test])/len(cat["coupled"])


def path(catalogs):
    deltas = list(map(events, catalogs))
    all_prices = np.unique(np.concatenate([v[0] for v in deltas]))[::-1]
    values = np.zeros((len(catalogs), 3, len(all_prices)+1))
    for j, (cat, (prices, change)) in enumerate(zip(catalogs, deltas)):
        ids = np.searchsorted(-all_prices, -prices) + 1
        values[j, :, 0] = [6., cat["model"][:, 0].sum()/len(cat["coupled"]),
                          cat["test"][:, 0].sum()/len(cat["coupled"])]
        np.add.at(values[j].T, ids, change.T)
    return all_prices, np.cumsum(values, axis=2)


def pilot_price(catalogs):
    prices, trace = path(catalogs)
    mean = trace.mean(axis=0)
    target = np.mean([c["coupled_model"].mean() for c in catalogs])
    cut = int(np.where(mean[1] <= target)[0][0])
    if cut == 0:
        return float("inf"), 0., 6., 0.
    mix = (target-mean[1, cut-1])/(mean[1, cut]-mean[1, cut-1])
    cost = (1-mix)*mean[0, cut-1] + mix*mean[0, cut]
    # Mode weights solved directly, without sorting improvements.
    risks = np.concatenate([c["model"]/(len(c["coupled"])*len(catalogs)) for c in catalogs])
    terms = np.repeat([1/(len(c["coupled"])*len(catalogs)) for c in catalogs],
                      [len(c["model"]) for c in catalogs])
    n = len(terms)
    constraints = csr_matrix((np.ones(3*n), (np.repeat(np.arange(n), 3), np.arange(3*n))),
                             shape=(n, 3*n))
    lp = linprog((terms[:, None]*SAMPLE_COUNTS).ravel(), A_ub=risks.reshape(1, -1),
                 b_ub=[target], A_eq=constraints, b_eq=np.ones(n), bounds=(0., 1.), method="highs")
    if not lp.success:
        raise ArithmeticError(lp.message)
    np.testing.assert_allclose(cost, lp.fun, atol=3e-6, rtol=0.)
    return float(prices[cut-1]), float(mix), float(cost), abs(float(cost - lp.fun))


def locked_policy(cat, price, mix):
    breakpoints, changes = events(cat)
    rates = (breakpoints > price) + mix*(breakpoints == price)
    count, model, test = changes @ rates + np.array(
        [6., cat["model"][:, 0].sum()/len(cat["coupled"]), cat["test"][:, 0].sum()/len(cat["coupled"])]
    )
    return float(count), float(model), float(test)


def matched_cost(cost, risk, target):
    if risk[0] <= target:
        return float(cost[0])
    hull = [0]
    for j in range(1, len(cost)):
        if risk[j] >= risk[hull[-1]] - 2e-14:
            continue
        while len(hull) >= 2:
            a, b = hull[-2:]
            bend = (cost[b]-cost[a])*(risk[j]-risk[b]) - (risk[b]-risk[a])*(cost[j]-cost[b])
            if bend > 0:
                break
            hull.pop()
        hull.append(j)
    x = np.searchsorted(-risk[hull], -target)
    if x == len(hull):
        raise ArithmeticError("The budget path must contain exact full retention.")
    a, b = hull[x-1:x+1]
    return float(cost[a] + (cost[b]-cost[a])*(target-risk[a])/(risk[b]-risk[a]))


def interval(values, masses):
    order = np.argsort(values)
    accumulate = np.cumsum(np.asarray(masses)[order]) / np.sum(masses)
    return [float(np.asarray(values)[order[np.searchsorted(accumulate, level)]]) for level in (.025, .975)]


def bootstrap(trace, outcomes):
    resamples = []
    for ids in combinations_with_replacement(range(3), 3):
        counts = np.bincount(ids, minlength=3)
        multiplicity = factorial(3)//int(np.prod([factorial(k) for k in counts]))
        resamples.append((counts/6, multiplicity))
    costs, ratios, masses = [], [], []
    for (wa, pa), (wb, pb) in cartesian(resamples, repeat=2):
        weight = np.r_[wa, wb]
        mean = np.einsum("f,fmp->mp", weight, trace)
        coupled, locked = weight @ outcomes
        costs.append(matched_cost(mean[0], mean[2], coupled))
        ratios.append(locked/coupled)
        masses.append(pa*pb)
    assert sum(masses) == 729
    return interval(costs, masses), interval(ratios, masses)


def file_row(cat, meta, cost):
    row = dict(meta)
    for key in ("coupled", "joint", "joint_pilot", "cap", "noise", "joint_cap", "joint_noise"):
        row[key] = float(cat[key].mean())
    for key in ("test", "model"):
        row[f"one_{key}"], row[f"two_{key}"], _ = cat[key].sum(axis=0)/len(cat["coupled"])
    row["max_joint_cap_ratio"] = float(np.max(cat["joint_cap"]/cat["cap"]))
    row["max_joint_noise_ratio"] = float(np.max(cat["joint_noise"]/cat["noise"]))
    for key in ("max_two_cap", "max_two_noise"):
        row[key] = float(cat[key[4:]].max())
    row["locked_cost"], row["locked_pilot"], row["locked_test"] = cost
    row["two_trace_maximum_tangent_gap_normalized"] = cat["gap"]
    return row


def noise_rows(catalogs, rows):
    records = []
    for cat, row in zip(catalogs, rows):
        feasible, active, trace = cat["trace_budget"]
        for i, flag in enumerate(feasible):
            records.append({
                "source": row["source"], "window": i, "pilot_target_attainable": flag.item(),
                "strict_noise_charge": active[i].item(), "coupled_test_mse": float(cat["coupled"][i]),
                **{key: float(x[i]) for key, x in trace.items()},
            })
    return records


def noise_summary(records):
    active = [row for row in records if row["strict_noise_charge"]]
    ratios = np.asarray([row["relative_noise_price"] for row in active])
    residual = np.asarray([row["cap_ratio"] for row in active])
    return {
        "total_windows": len(records),
        "pilot_target_unattainable": sum(not row["pilot_target_attainable"] for row in records),
        "pilot_target_already_attained_at_minimum_noise": sum(
            row["pilot_target_attainable"] and not row["strict_noise_charge"] for row in records),
        "strict_noise_charge_windows": len(active),
        "relative_noise_price_quantiles_0_50_95": np.quantile(ratios, [0., .5, .95]).tolist(),
        "worst_risk_cap_violations_at_minimum_noise": int((residual > 1.01+1e-9).sum()),
        "maximum_primal_dual_gap_relative_to_base_noise": max(row["primal_dual_gap"] for row in active),
        "test_mse_ratio_to_coupling_in_strict_subset": (
            sum(row["test"] for row in active)/sum(row["coupled_test_mse"] for row in active)),
    }


def main():
    release = json.loads((OUT/"native_sciospec_controls.json").read_text())["steady"]
    pilot_inputs = [read_member(member) for member in json.loads(LOCK.read_text())["members"]
                    if member["role"] == "pilot"]
    moment = np.mean([residual_moment(data, "steady") for data, _ in pilot_inputs], axis=0)
    scale = np.sqrt(np.trace(moment)/len(moment))
    np.testing.assert_allclose(scale, release["normalization_scale_in_raw_units"], atol=1e-12)
    moment /= scale**2
    pilot = [catalog(data, scale, moment) for data, _ in pilot_inputs]
    price, mix, pilot_count, pilot_check = pilot_price(pilot)

    inputs = [read_member(member) for member in json.loads(STEADY_LOCK.read_text())["members"]]
    test = [catalog(data, scale, moment, diagnose=True) for data, _ in inputs]
    locked = [locked_policy(cat, price, mix) for cat in test]
    rows = [file_row(cat, metadata, value) for cat, (_, metadata), value in zip(test, inputs, locked)]
    with (OUT/"native_sciospec_controls.csv").open() as source:
        originals = {row["source"]: row for row in csv.DictReader(source)
                     if row["variant"] == "steady" and row["role"] == "test"}
    for row in rows:
        for current, before in (("coupled", "coupled_mse"), ("one_test", "product_mse")):
            np.testing.assert_allclose(row[current], float(originals[row["source"]][before]),
                                       rtol=1e-10, atol=1e-12)
        assert row["sha256"] == originals[row["source"]]["sha256"]

    _, trace = path(test)
    aggregate = trace.mean(axis=0)
    outcomes = np.asarray([[row["coupled"], row["locked_test"]] for row in rows])
    coupled, locked_error = outcomes.mean(axis=0)
    locked_scalars = np.mean([row["locked_cost"] for row in rows])
    best = matched_cost(aggregate[0], aggregate[2], coupled)
    independent_check = linprog(aggregate[0], A_ub=aggregate[2:3], b_ub=[coupled],
                                A_eq=np.ones_like(aggregate[2:3]), b_eq=[1.], method="highs")
    if not independent_check.success:
        raise ArithmeticError(independent_check.message)
    np.testing.assert_allclose(best, independent_check.fun, atol=2e-8, rtol=0.)
    cost_ci, locked_ci = bootstrap(trace, outcomes)
    mean = {key: float(np.mean([row[key] for row in rows]))
            for key in ("joint", "joint_cap", "joint_noise", "cap", "noise", "one_test", "two_test")}
    result = {
        "windows": sum(row["complete_windows"] for row in rows),
        "radius_files": len(rows),
        "coupled_scalars": 6,
        "coupled_mse": float(coupled),
        "one_trace_product_mse": mean["one_test"],
        "two_traces_in_each_group_mse": mean["two_test"],
        "best_independent_matched_scalars": best,
        "matched_scalars_paired_radius_interval": cost_ci,
        "best_independent_matched_audit_bytes": 4+8*best,
        "matched_audit_bytes_paired_radius_interval": (4+8*np.array(cost_ci)).tolist(),
        "best_independent_matched_bytes_with_shared_context": 76+8*best,
        "coupled_audit_bytes": 52,
        "coupled_bytes_with_shared_context": 124,
        "whole_frame_independent_matched_scalars": release["interpolated_independent_scalars"],
        "whole_frame_independent_matched_audit_bytes": release["interpolated_independent_bytes"],
        "pilot_locked_price_per_scalar": price,
        "pilot_locked_tie_upgrade_probability": mix,
        "pilot_locked_calibration_scalars": pilot_count,
        "pilot_locked_test_scalars": float(locked_scalars),
        "pilot_locked_test_mse_relative_to_coupling": float(locked_error/coupled),
        "locked_relative_mse_paired_radius_interval": locked_ci,
        "joint_decoder_six_scalar_mse": mean["joint"],
        "joint_decoder_mse_relative_to_coupling": mean["joint"]/coupled,
        "joint_decoder_mean_white_noise_ratio_to_fixed_product": mean["joint_noise"]/mean["noise"],
        "joint_decoder_mean_worst_risk_ratio_to_fixed_product": mean["joint_cap"]/mean["cap"],
        "joint_decoder_max_worst_risk_ratio_to_fixed_product": max(row["max_joint_cap_ratio"] for row in rows),
        "two_trace_maximum_tangent_gap_normalized": max(cat["gap"] for cat in pilot + test),
        "pilot_allocation_lp_discrepancy": pilot_check,
        "heldout_cost_lp_discrepancy": abs(best-independent_check.fun),
    }
    with (OUT/"native_budget_files.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    noise_records = noise_rows(test, rows)
    result["fixed_product_noise_price"] = noise_summary(noise_records)
    with (OUT/"native_budget_noise.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, noise_records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(noise_records)
    text = json.dumps(result, indent=2, allow_nan=False)
    (OUT/"native_budget.json").write_text(text+"\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
