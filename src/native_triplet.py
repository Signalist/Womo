"""Design three-group readouts for forecast choice at fixed second moments."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from joint_decode_data import read_weather, weather_members
from native_menu_weather import BASIS, FIT, forecast, restricted, sources
from native_product import FLOOR, floored
from ndbc_deployment import COLUMNS, ROOT, fetch

LOCK = Path("configs/icml/native_triplet.json")
OLD = Path("configs/icml/joint_decode_weather_lock.json")
OUT = Path("results/icml")
ROWS = OUT / "native_triplet_sites.csv"
SUMMARY = OUT / "native_triplet.json"
CONTROLS = OUT / "native_triplet_checks.json"
GROUP = np.arange(18).reshape(3, 2, 3).transpose(0, 2, 1)
CHOICES = np.asarray(list(product(range(3), repeat=3)))
MASKS = GROUP[np.arange(3), CHOICES].reshape(len(CHOICES), -1)
METHODS = ("product", "triplet", "oracle", "conditional_product", "prefix_only")


def moment_constraints(sizes):
    states = np.asarray(list(product(*(range(size) for size in sizes))))
    basis = [np.ones(len(states))]
    for g, size in enumerate(sizes):
        basis.extend(states[:, g] == i for i in range(size-1))
    for g, h in combinations(range(len(sizes)), 2):
        basis.extend((states[:, g] == i) & (states[:, h] == j)
                     for i in range(sizes[g]-1) for j in range(sizes[h]-1))
    return np.asarray(basis, dtype=float)


A = moment_constraints((3, 3, 3))
PROJECTION = np.linalg.pinv(A)
FULL_A = np.vstack([((CHOICES[:, g] == i) & (CHOICES[:, h] == j))
                    for g, h in combinations(range(3), 2) for i, j in product(range(3), repeat=2)]).astype(float)


def design_cost(cost, independent, check=False):
    """Minimize mask cost while keeping the product law's pair marginals."""
    objective = cost - A.T @ (PROJECTION.T @ cost)
    width = np.max(np.abs(objective))
    if width <= 1e-14 * max(1., np.max(np.abs(cost))):
        return independent, 0., 0.
    objective /= width
    marginals = A @ independent
    solved = linprog(objective, A_eq=A, b_eq=marginals, bounds=(0., None), method="highs-ds",
                     options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9})
    if not solved.success:
        raise ArithmeticError(solved.message)
    change = solved.x - independent
    change -= PROJECTION @ (A @ change)
    law = independent + change/(max(1., np.max(-change/independent))*(1+1e-11))
    np.testing.assert_array_less(-1e-14, law)
    dual = solved.eqlin.marginals
    lower = dual @ marginals - max(0., np.max(A.T @ dual - objective))
    gap = objective @ law - lower
    if gap > 2e-6:
        raise ArithmeticError(f"Excessive corrected primal-dual gap {gap:.3g}.")
    agreement = 0.
    if check:
        other = linprog(objective, A_eq=FULL_A, b_eq=FULL_A @ independent,
                        bounds=(0., None), method="highs-ipm")
        if not other.success:
            raise ArithmeticError(other.message)
        agreement = abs(objective @ law - other.fun)
        np.testing.assert_array_less(agreement, 2e-6)
    return law, float(gap), float(agreement)


def geometry(d, moment):
    energy = np.stack([np.column_stack([
        np.einsum("nio,ij,njo->n", d[:, ids], moment[np.ix_(ids, ids)], d[:, ids])
        for ids in group]) for group in GROUP], axis=1)
    probabilities = np.asarray([[floored(group, FLOOR) for group in row] for row in energy])
    local = probabilities[:, np.arange(3), CHOICES]
    independent = local.prod(axis=-1)
    inclusion = np.repeat(local, 2, axis=2)
    return independent, d[:, MASKS]/inclusion[:, :, :, None], inclusion


def forecasts(record, fit, old):
    ridge = forecast(record, old["model"])[:, :18]
    reduced = forecast(restricted(record), fit["reduced_model"])[:, :18]
    issued = np.stack([record.persistence[:, :18], reduced, ridge], axis=-1)
    anchor = ridge + np.asarray(old["moments"]["center"])[:18]
    return issued, anchor


def prepare_pilot(fit, old):
    cases = sources(weather_members("pilot"))
    for case, original in zip(cases, old["pilot"], strict=True):
        if case.metadata != original:
            raise ValueError(f"Changed pilot archive or eligibility for {case.metadata['source']}.")
    prefix = np.concatenate([case.features[:, :9] for case in cases])
    residuals = np.concatenate([case.future[:, :18]-forecasts(case, fit, old)[1] for case in cases])
    return prefix/prefix.std(axis=0), prefix.std(axis=0), residuals


def regret(guesses, scores):
    winners = np.argmin(guesses @ BASIS.T, axis=-1)
    chosen = np.take_along_axis(scores[..., None, :], winners[..., None], axis=-1)[..., 0]
    return chosen - scores.min(axis=-1)[..., None], winners


def nearest_costs(features, d, known, weights, pilot):
    prefix, scale, residuals = pilot
    difference = features[:, None, :9]/scale - prefix
    nearest = np.argsort(np.sum(difference**2, axis=2), axis=1, kind="stable")[:, :128]
    r = residuals[nearest]
    hypothetical = (known[:, None] + np.einsum("nki,nio->nko", r, d)) @ BASIS.T
    sampled = known[:, None, None] + np.einsum("nksi,nsio->nkso", r[:, :, MASKS], weights)
    costs, _ = regret(sampled, hypothetical)
    return costs.mean(axis=1), r.mean(axis=1)


def score_batch(features, issued, anchor, target, moment, pilot, check):
    d = -2*(issued @ BASIS)/18
    known = ((issued-anchor[:, :, None])**2).mean(axis=1) @ BASIS
    product_law, weights, inclusion = geometry(d, moment)
    pilot_cost, mean = nearest_costs(features, d, known, weights, pilot)
    found = [design_cost(cost, ref, check and i == 0)
             for i, (cost, ref) in enumerate(zip(pilot_cost, product_law))]
    law, gaps, checks = map(np.asarray, zip(*found))
    marginals = law @ FULL_A.T - product_law @ FULL_A.T
    largest_pair_deviation = np.max(np.abs(marginals))
    np.testing.assert_array_less(largest_pair_deviation, 1e-11)

    # All choices are fixed before the sealed residual is used below.
    residual = target - anchor
    full_score = np.mean((target[:, :, None]-issued)**2, axis=1)
    exact = full_score @ BASIS
    estimated = known[:, None] + np.einsum("nsi,nsio->nso", residual[:, MASKS], weights)
    adjust = (((target[:, MASKS, None]-issued[:, MASKS])**2 -
               (anchor[:, MASKS, None]-issued[:, MASKS])**2)/inclusion[:, :, :, None]).sum(axis=2)/18.
    direct = known[:, None] + adjust @ BASIS
    np.testing.assert_allclose(direct, estimated, atol=5e-12, rtol=1e-10)
    errors = estimated - exact[:, None]
    np.testing.assert_allclose(np.einsum("ns,nso->no", law, estimated), exact, atol=5e-12, rtol=1e-10)
    np.testing.assert_allclose(np.einsum("ns,nso->no", product_law, estimated), exact, atol=5e-12, rtol=1e-10)
    covariance_change = np.einsum("ns,nso,nsp->nop", law-product_law, errors, errors)
    noise_each = np.sum(weights**2, axis=(2, 3))
    noise_delta = (law-product_law)*noise_each
    np.testing.assert_allclose(covariance_change, 0., atol=2e-11, rtol=0.)
    np.testing.assert_allclose(noise_delta.sum(axis=1), 0., atol=2e-11, rtol=0.)
    realized, winners = regret(estimated, full_score)
    oracle = np.stack([design_cost(cost, ref)[0] for cost, ref in zip(realized, product_law)])
    std = np.stack([np.linalg.solve(moment[np.ix_(ids, ids)], (moment @ d)[:, ids]) for ids in MASKS], axis=1)
    prefix = known + np.einsum("ni,nio->no", mean, d)
    conditional = prefix[:, None] + np.einsum("nsi,nsio->nso", (residual-mean)[:, MASKS], std)
    conditional_regret, _ = regret(conditional, full_score)
    prefix_regret, _ = regret(prefix[:, None], full_score)
    repeated = np.stack([product_law, law, oracle])
    regret_sum = np.einsum("kns,ns->k", repeated, realized)
    mistaken = winners != np.argmin(full_score, axis=1)[:, None]
    return {
        **dict(zip(METHODS, [*regret_sum, float(np.sum(product_law*conditional_regret)), float(prefix_regret.sum())])),
        "mse_product": float(np.sum(product_law*np.sum(errors**2, axis=2))),
        "mse_triplet": float(np.sum(law*np.sum(errors**2, axis=2))),
        "mistake_product": float(np.sum(product_law*mistaken)),
        "mistake_triplet": float(np.sum(law*mistaken)),
        "pilot_regret_product": float(np.sum(product_law*pilot_cost)),
        "pilot_regret_triplet": float(np.sum(law*pilot_cost)),
        "changed_law": int((np.max(np.abs(law-product_law), axis=1) > 1e-8).sum()),
        **{f"winner_{i}": int((full_score.argmin(axis=1) == i).sum()) for i in range(3)},
    }, {
        "max_pair_difference": float(largest_pair_deviation),
        "max_covariance_difference": float(np.abs(covariance_change).max()),
        "max_white_noise_difference": float(np.max(np.abs(noise_delta.sum(axis=1)))),
        "max_direct_score_difference": float(np.max(np.abs(direct-estimated))),
        "max_lp_gap": float(gaps.max()),
        "max_independent_lp_disagreement": float(checks.max()),
    }


def site(job):
    key, path, fit, old, pilot = job
    with gzip.open(path, "rt", encoding="ascii") as stream:
        schema = stream.readline().split()
    if not set(COLUMNS).issubset(schema):
        return dict(cohort="weather",group=key[0],source=f"{key[1]}-{key[2]}",possible=730, observed=0,
                    sha256=sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
                    exclusion="missing meteorological column")
    record = read_weather(path, *key)
    row = record.metadata
    row["exclusion"] = "" if len(record.features) else "no eligible complete window"
    if not len(record.features):
        return row
    issued, anchor = forecasts(record, fit, old)
    moment = np.asarray(old["moments"]["covariance"])[:18, :18]
    row.update(evaluate(record.features, issued, anchor, record.future[:, :18], moment, pilot))
    return row


def evaluate(features, issued, anchor, target, moment, pilot):
    sums, peaks = {}, {}
    n = len(anchor)
    for start in range(0, n, 32):
        part = slice(start, start+32)
        totals, checks = score_batch(features[part], issued[part], anchor[part], target[part],
                                     moment, pilot, check=start == 0)
        sums = {k: sums.get(k, 0)+value for k, value in totals.items()}
        peaks = {k: max(peaks.get(k, 0), value) for k, value in checks.items()}
    return {**{k: value if k.startswith("winner_") or k == "changed_law" else float(value/n)
               for k, value in sums.items()}, **peaks}


def summarize(rows):
    valid = [row for row in rows if int(row["observed"])]
    groups = sorted({row["group"] for row in valid})
    keys = [*METHODS, "mse_product", "mse_triplet", "mistake_product", "mistake_triplet",
            "pilot_regret_product", "pilot_regret_triplet"]
    pooled = np.stack([np.mean([[float(row[key]) for key in keys] for row in valid if row["group"] == group], axis=0)
                       for group in groups])
    resampler = np.random.default_rng(49524)
    draws = pooled[resampler.integers(len(groups), size=(50000, len(groups)))].mean(axis=1)
    interval = np.quantile(draws[:, 1]/draws[:, 0], [.025, .975])
    ratio = float(pooled[:, 1].mean()/pooled[:, 0].mean())
    outcome = {
        "scheduled_station_years": len(rows), "eligible_station_years": len(valid),
        "eligible_regions": len(groups), "windows": sum(int(row["observed"]) for row in valid),
        "regret_ratio": ratio, "paired_region_interval": interval.tolist(),
        "primary_criterion_met": bool(len(groups) >= 6 and interval[-1] < 1 and ratio <= .98),
        "region_ratios": dict(zip(groups, (pooled[:, 1]/pooled[:, 0]).tolist())),
        "region_averages": dict(zip(keys, pooled.mean(axis=0).tolist())),
        "oracle_gain_fraction": float(1-pooled[:, 2].mean()/pooled[:, 0].mean()),
        "changed_law_windows": sum(int(r["changed_law"]) for r in valid),
        "reference_winner_counts": [sum(int(r[f"winner_{i}"]) for r in valid) for i in range(3)],
        "excluded": [row["source"] for row in rows if not int(row["observed"])],
        "numerical_checks": {key: max(float(row[key]) for row in valid) for key in valid[0] if key.startswith("max_")},
    }
    payload = json.dumps(outcome, indent=2, allow_nan=False) + "\n"
    SUMMARY.write_text(payload)
    print(payload, end="")


def test():
    lock = json.loads(LOCK.read_text())
    for parent in (FIT, OLD):
        if sha256(parent.read_bytes()).hexdigest() != lock["parent_locks"][parent.name]:
            raise ValueError(f"Parent lock {parent.name} differs.")
    old = json.loads(OLD.read_text())
    fit = json.loads(FIT.read_text())
    pilot = prepare_pilot(fit, old)
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch, lock["members"]))
    jobs = [(key, path, fit, old, pilot) for key, path in zip(lock["members"], paths, strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(site, jobs))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with ROWS.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)


def controls():
    signs = np.asarray(list(product((-1, 1), repeat=3)))
    parity = np.prod(signs, axis=1)
    probabilities = np.stack([np.full(8, 1/8), (1+parity)/8, (1-parity)/8])
    # Two forecasts -1.5 and +1.5 make the full mean-square-loss gap
    # the sum of the six targets. Doubling sampled contributions is unbiased.
    target = 1/3 + np.array([[[.5, -.5]], [[-.5, .5]]])
    target = np.repeat(target, 3, axis=1)
    full = ((target+1.5)**2 - (target-1.5)**2).mean(axis=(1, 2))
    np.testing.assert_allclose(full, 2., atol=1e-14)
    estimates = (2*target[:, np.arange(3), (signs < 0).astype(int)]).sum(axis=2)
    np.testing.assert_allclose(estimates, np.stack([2+signs.sum(axis=1), 2-signs.sum(axis=1)]), atol=1e-14)
    estimates = np.rint(estimates)
    regrets = probabilities @ (2*(estimates.T < 0))
    np.testing.assert_array_equal(regrets, [[.25, .25], [0., .5], [.5, 0.]])
    np.testing.assert_array_equal(probabilities @ ((estimates.T-2)**2), np.full((3, 2), 3.))
    np.testing.assert_array_equal(probabilities @ estimates.T, np.full((3, 2), 2.))
    dimensions = {}
    for shape in ((2, 2), (2, 2, 2), (3, 3, 3), (2, 3, 4), (2, 2, 3, 4)):
        constraint = moment_constraints(shape)
        degrees = np.array(shape)-1
        count = 1+degrees.sum()+sum(degrees[g]*degrees[h] for g,h in combinations(range(len(shape)), 2))
        rank = int(np.linalg.matrix_rank(constraint))
        assert rank == count
        dimensions["x".join(map(str, shape))] = int(np.prod(shape))-rank

    # With a scalar unit coefficient on every coordinate, each off-diagonal
    # coefficient moment directly identifies the corresponding pair probability.
    independent = np.full(len(CHOICES), 1/len(CHOICES))
    ones = np.eye(3)[CHOICES].reshape(len(CHOICES), 9)
    coefficient_error = 3*ones - 1
    before = coefficient_error.T @ (independent[:, None]*coefficient_error)
    control_rng = np.random.default_rng(2602)
    max_exact, max_quadratic = 0., 0.
    for _ in range(32):
        cost = control_rng.normal(size=len(CHOICES))
        selected, _, _ = design_cost(cost, independent, check=True)
        covariance = coefficient_error.T @ (selected[:, None]*coefficient_error)
        np.testing.assert_allclose(covariance, before, atol=1e-12, rtol=0.)
        quadratic = (coefficient_error @ control_rng.normal(size=9))**2
        max_quadratic = max(max_quadratic, abs((selected-independent) @ quadratic))
        max_exact = max(max_exact, np.max(np.abs(covariance-before)))
    perturb = independent.copy()
    # Shift between two choices in opposite groups while preserving singles.
    perturb[[0, 12]] += .02
    perturb[[3, 9]] -= .02
    np.testing.assert_allclose(perturb @ ones, independent @ ones, atol=1e-12)
    covariance = coefficient_error.T @ (perturb[:, None]*coefficient_error)
    lower_order_break = float(np.max(np.abs(covariance-before)))
    assert lower_order_break > .17
    orthogonal_error = 3*ones[:, [0, 3]]-1
    shift = orthogonal_error.T @ ((perturb-independent)[:, None]*orthogonal_error)
    np.testing.assert_allclose(shift, [[0, .18], [.18, 0]], atol=1e-14)
    result = {"pair_preserving_dimensions": dimensions, "binary_regrets": regrets.tolist(),
              "binary_mse": 3., "max_operator_change": max_exact, "max_quadratic_change": max_quadratic,
              "single_marginals_only_operator_change": lower_order_break,
              "orthogonal_contrast_counterexample": {"trace_change": float(np.trace(shift)),
                                                    "cross_covariance_change": float(shift[0, 1])}}
    CONTROLS.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "test", "stats"))
    mode = parser.parse_args().mode
    if mode == "test":
        test()
    elif mode == "check":
        controls()
    else:
        with ROWS.open() as stream:
            summarize(list(csv.DictReader(stream)))
