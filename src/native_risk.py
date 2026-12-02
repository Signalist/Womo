"""Bound targetwise selection regret while preserving an unbiased audit's covariance."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from joint_decode_data import read_weather
from native_triplet import (
    A, BASIS, CHOICES, FIT, FULL_A, GROUP, MASKS, OLD, PROJECTION, design_cost, forecasts,
    geometry, moment_constraints, nearest_costs, prepare_pilot, regret,
)
from ndbc_deployment import COLUMNS, ROOT, fetch

OUT = Path("results/icml")
LOCK = Path("configs/icml/native_risk.json")
ROWS = OUT / "native_risk_weather_files.csv"
RESULT = OUT / "native_risk_weather.json"
METHODS = ("product", "uncapped", "rescaled", "capped", "oracle")
BINARY = np.asarray(list(product((0, 1), repeat=3)))
MATCH_PARITY = (BINARY.sum(axis=1) % 2 == 1)
NUMERIC = {"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9}


def solve_capped(cost, reference, cap, *, constraints=A, projection=PROJECTION):
    """Minimize pilot regret subject to the original moments and a density cap."""
    objective = cost - constraints.T @ (projection.T @ cost)
    scale = np.max(np.abs(objective))
    if scale <= 1e-14 * max(1., np.max(np.abs(cost))):
        return reference, 0.
    objective /= scale
    marginals = constraints @ reference
    upper = cap*reference
    solution = linprog(
        objective, A_eq=constraints, b_eq=marginals, bounds=np.column_stack([np.zeros(len(cost)), upper]),
        method="highs-ds", options=NUMERIC,
    )
    if not solution.success:
        raise ArithmeticError(solution.message)
    delta = solution.x-reference
    delta -= projection @ (constraints @ delta)
    relative = delta/reference
    shrink = max(1., float(-relative.min()), float(relative.max())/(cap-1.))
    law = reference+delta/(shrink*(1+1e-11))
    dual = solution.eqlin.marginals
    lower = dual @ marginals + np.minimum(0., objective-constraints.T @ dual) @ upper
    gap = float(objective @ law - lower)
    if not -1e-10 <= gap <= 2e-7:
        raise ArithmeticError(f"Capped law's normalized primal-dual gap: {gap:.3g}.")
    return law, max(0., gap)


def rescale(law, reference, cap):
    largest = np.max((law-reference)/reference)
    if largest <= cap-1.:
        return law
    return reference+(law-reference)*((cap-1.)/largest)


def exact_endpoints(selected, cap=None):
    """Probability extrema for a chosen mask from its collapsed 2 x 2 x 2 table."""
    mass = np.where(BINARY, selected[..., None, :], 1.-selected[..., None, :]).prod(axis=-1)
    even = mass[..., MATCH_PARITY].min(axis=-1)
    odd = mass[..., ~MATCH_PARITY].min(axis=-1)
    center = mass[..., -1]
    if cap is None:
        return center-even, center+odd
    return center-np.minimum(even,(cap-1.)*odd), center+np.minimum(odd,(cap-1.)*even)


def score_batch(features, issued, anchor, target, moment, pilot, cap):
    d = -2*(issued @ BASIS)/18
    offset = ((issued-anchor[:, :, None])**2).mean(axis=1) @ BASIS
    reference, weights, inclusion = geometry(d, moment)
    pilot_cost, _ = nearest_costs(features, d, offset, weights, pilot)
    uncapped = np.stack([design_cost(cost, ref)[0] for cost, ref in zip(pilot_cost, reference)])
    scaled = np.stack([rescale(law, ref, cap) for law, ref in zip(uncapped, reference)])
    capped, lp_gaps = map(np.asarray, zip(*(solve_capped(cost, ref, cap)
                                          for cost, ref in zip(pilot_cost, reference))))
    laws = np.stack([reference, uncapped, scaled, capped])
    pilot_value = np.einsum("kns,ns->kn", laws, pilot_cost)
    np.testing.assert_array_less(pilot_value[3]-pilot_value[2], 1e-9)
    ratios = laws / reference
    np.testing.assert_array_less(-1e-12, laws)
    np.testing.assert_array_less(np.max(ratios[2:]), cap+1e-10)

    # Targets enter after the four deployment laws are determined.
    residual = target-anchor
    scores = np.mean((target[:, :, None]-issued)**2, axis=1)
    estimated = offset[:, None]+np.einsum("nsi,nsio->nso", residual[:, MASKS], weights)
    direct_contributions = ((target[:, MASKS, None]-issued[:, MASKS])**2
                            -(anchor[:, MASKS, None]-issued[:, MASKS])**2)
    direct = offset[:, None] + ((direct_contributions/inclusion[..., None]).sum(axis=2)/18.) @ BASIS
    direct_difference = np.max(np.abs(direct-estimated))
    np.testing.assert_allclose(direct,estimated,atol=5e-12,rtol=1e-10)
    realized, _ = regret(estimated, scores)
    oracle = np.stack([solve_capped(loss, ref, cap)[0] for loss, ref in zip(realized, reference)])
    value = np.einsum("kns,ns->kn", np.concatenate([laws, oracle[None]]), realized)
    np.testing.assert_array_less(value[3:]-cap*value[:1], 2e-12)
    np.testing.assert_array_less(value[2]-cap*value[0], 2e-12)
    np.testing.assert_array_less(value[4]-value[3], 1e-9)

    pair = np.max(np.abs((laws-reference)@FULL_A.T))
    error = estimated-(scores@BASIS)[:, None]
    covariance = np.max(np.abs(np.einsum("kns,nso,nsp->knop", laws-reference, error, error)))
    noise = np.max(np.abs(np.einsum("kns,nsio,nsio->kn", laws-reference, weights, weights)))
    exact = np.max(np.abs(np.einsum("kns,nso->kno", laws, estimated)-scores@BASIS))
    np.testing.assert_array_less([pair,covariance,noise,exact], [2e-12,2e-10,2e-10,2e-11])

    selected = inclusion[:,:,::2]
    _, probability_ceiling = exact_endpoints(selected)
    max_feasible_ratio = np.max(probability_ceiling/reference, axis=-1)
    peak_ratio = ratios.max(axis=-1)
    np.testing.assert_array_less(peak_ratio[1]-max_feasible_ratio, 2e-10)
    options = np.linalg.svd(d[:, GROUP].reshape(len(d), 9, 2, 2), compute_uv=False)
    full_rank = (options[..., -1] > 1e-10*options[..., 0]).all(axis=1)
    observed_ratio = np.divide(value, value[:1], out=np.ones_like(value), where=value[:1]>0.)
    totals = dict(zip(METHODS, value.sum(axis=1)))
    for k, name in enumerate(METHODS[1:-1], 1):
        totals[f"worse_{name}"] = np.count_nonzero(value[k]>value[0]+1e-14)
        totals[f"pilot_{name}"] = pilot_value[k].sum()
    totals.update(
        pilot_product=pilot_value[0].sum(), sharp_window_fraction=full_rank.sum(),
        reversal_range_fraction=np.count_nonzero((cap-1.)*(max_feasible_ratio-1.)<=1.),
        uncapped_multiplier=peak_ratio[1].sum(), capped_multiplier=peak_ratio[3].sum(),
        possible_multiplier=max_feasible_ratio.sum(),
    )
    checks = dict(pair=pair, covariance=covariance, white_noise=noise, score=exact,
                  direct_score=direct_difference, lp_gap=lp_gaps.max(), uncapped_limit=peak_ratio[1].max(),
                  capped_limit=peak_ratio[3].max(), capped_observed=observed_ratio[3].max())
    return totals, checks


def station(job):
    key, path, fit, old, pilot, cap = job
    digest = sha256(path.read_bytes()).hexdigest()
    row = dict(group=key[0], source=f"{key[1]}-{key[2]}", sha256=digest, raw_bytes=path.stat().st_size,
               windows=0, exclusion="")
    with gzip.open(path, "rt", encoding="ascii") as stream:
        if not set(COLUMNS).issubset(stream.readline().split()):
            row["exclusion"] = "missing meteorological column"
            return row
    record = read_weather(path, *key)
    count = len(record.features)
    if not count:
        row["exclusion"] = "no complete window"
        return row
    issued, anchor = forecasts(record, fit, old)
    moment = np.asarray(old["moments"]["covariance"])[:18,:18]
    totals, peaks = {}, {}
    for start in range(0, count, 32):
        part = slice(start,start+32)
        values, checks = score_batch(record.features[part], issued[part], anchor[part],
                                     record.future[part,:18], moment, pilot, cap)
        for key, value in values.items():
            totals[key] = totals.get(key, 0.) + float(value)
        for key, value in checks.items():
            peaks[key] = max(peaks.get(key, 0.), float(value))
    return {**row, "windows":count, **{key:value/count for key,value in totals.items()},
            **{f"max_{key}":value for key,value in peaks.items()}}


def summarize(rows, config):
    valid = [row for row in rows if int(row["windows"])]
    groups = sorted({row["group"] for row in valid})
    reserved = {"group","source","sha256","raw_bytes","windows","exclusion"}
    keys = [key for key in valid[0] if key not in reserved and not key.startswith("max_")]
    pooled = np.stack([np.mean([[float(row[key]) for key in keys] for row in valid if row["group"]==group],
                               axis=0) for group in groups])
    avg = dict(zip(keys, pooled.mean(axis=0).tolist()))
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = pooled[rng.integers(len(groups),size=(50_000,len(groups)))].mean(axis=1)
    compared = {}
    for name in ("product","rescaled","uncapped"):
        denominator = keys.index(name)
        numerator = keys.index("capped")
        compared[name] = dict(ratio=avg["capped"]/avg[name],
                              interval=np.quantile(draws[:,numerator]/draws[:,denominator],[.025,.975]).tolist(),
                              regions_improved=int((pooled[:,numerator]<pooled[:,denominator]).sum()))
    saved = avg["product"]-avg["uncapped"]
    result = dict(
        cap=config["cap"], scheduled=len(rows), eligible=len(valid), regions=len(groups),
        windows=sum(int(row["windows"]) for row in valid), pooled=avg, capped_to=compared,
        fraction_uncapped_gain_retained=(avg["product"]-avg["capped"])/saved if saved>0. else None,
        primary_criterion_met=(len(groups)>=6 and compared["rescaled"]["ratio"]<=.998
                               and compared["product"]["ratio"]<=.995
                               and all(compared[key]["interval"][1]<1. for key in ("rescaled","product"))),
        numerical_checks={key:max(float(row[key]) for row in valid) for key in valid[0]
                          if key.startswith("max_")},
        exclusions={row["source"]:row["exclusion"] for row in rows if not int(row["windows"])},
    )
    write(RESULT,result)


def write(path, result):
    content = json.dumps(result,indent=2,allow_nan=False)+"\n"
    path.write_text(content)
    print(content,end="",flush=True)


def weather(config):
    for path in (FIT,OLD):
        if sha256(path.read_bytes()).hexdigest()!=config["parent_locks"][path.name]:
            raise ValueError(f"Changed ancestor lock: {path.name}")
    fit, old = [json.loads(path.read_text()) for path in (FIT,OLD)]
    pilot = prepare_pilot(fit,old)
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch,config["weather"]))
    jobs = [(key,path,fit,old,pilot,config["cap"]) for key,path in zip(config["weather"],paths,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(station,jobs))
    with ROWS.open("w",newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream,fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,config)


def controls():
    rng = np.random.default_rng(29625)
    maximum_error = 0.
    ceiling_error = 0.
    checks = 0
    lifted_checks = 0
    for sizes in [(2,2,2),(3,3,3),(4,2,3)]:
        masks = np.asarray(list(product(*(range(size) for size in sizes))))
        constraints = moment_constraints(sizes)
        for run in range(16):
            groups = [.002 + (1.-.002*size)*rng.dirichlet(np.full(size,.2 if run%2 else 1.3))
                      for size in sizes]
            choice_mass = np.stack([g[masks[:, i]] for i,g in enumerate(groups)],axis=-1)
            ref = choice_mass.prod(axis=-1)
            cap = rng.choice([1.01,1.25,1.75,3.])
            lower, upper = exact_endpoints(choice_mass,cap)
            _, unbounded_upper = exact_endpoints(choice_mass)
            for mask in (0,len(masks)//2,len(masks)-1,rng.integers(len(masks))):
                unit = np.eye(len(masks))[mask]
                for direction, value in ((1.,lower[mask]),(-1.,upper[mask])):
                    solved = linprog(direction*unit, A_eq=constraints, b_eq=constraints@ref,
                                     bounds=np.column_stack([np.zeros(len(ref)),cap*ref]),
                                     method="highs-ipm",options=NUMERIC)
                    assert solved.success, (sizes, run, mask, direction, solved.message)
                    maximum_error = max(maximum_error,abs(solved.x[mask]-value))
                    collapse = (masks==masks[mask])
                    cells = collapse@np.array([4,2,1])
                    mass = np.bincount(cells,ref,minlength=8)
                    shift = value-ref[mask]
                    if np.min(mass)>0.:
                        sign = np.where(MATCH_PARITY,1.,-1.)
                        lifted = ref*(1.+(shift*sign/mass)[cells])
                        np.testing.assert_allclose(constraints@lifted,constraints@ref,atol=1e-12,rtol=0.)
                        np.testing.assert_array_less(-1e-9,lifted)
                        np.testing.assert_array_less(lifted,cap*ref+1e-9)
                        np.testing.assert_allclose(lifted[mask],value,atol=1e-11,rtol=0.)
                        lifted_checks += 1
                    checks += 1
                free = linprog(-unit,A_eq=constraints,b_eq=constraints@ref,bounds=(0.,None),
                               method="highs-ipm",options=NUMERIC)
                assert free.success, (sizes, run, mask, free.message)
                ceiling_error = max(ceiling_error,abs(free.x[mask]-unbounded_upper[mask]))
    np.testing.assert_array_less(max(maximum_error,ceiling_error),2e-8)

    # Forecasters predict (0,0), (1,0), and (0,1) at every option. Invert
    # their two independent squared-loss contrasts to realize one wrong mask.
    masks_to_check = 0
    for _ in range(12):
        groups = rng.dirichlet(np.ones(3),size=3)
        selected = groups[np.arange(3),CHOICES]
        reference = selected.prod(axis=-1)
        law,_ = solve_capped(rng.normal(size=len(MASKS)),reference,1.25)
        predicted = np.tile([[0.,1.,0.],[0.,0.,1.]],(9,1))
        for pick in CHOICES:
            weight = np.sum(1.-groups[np.arange(3),pick])
            eps = min(.5,weight/2.)
            gap = float(rng.uniform(.1,3.))
            local = ((np.arange(3)!=pick[:,None])-eps/3)*gap/(weight-eps)
            known = .5
            target = 9.*groups[:,:,None]*(known/3.-np.stack([local,np.full_like(local,1.)],axis=-1))
            full = ((target.reshape(-1,1)-predicted)**2).mean(axis=0)
            np.testing.assert_allclose(full[1:]-full[0],[gap,3.],atol=2e-11,rtol=0.)
            acquired = target[np.arange(3),CHOICES]
            estimates = known- (acquired/(selected[:,:,None]*9.)).sum(axis=1)
            winner = np.argmin(np.column_stack([np.zeros(len(MASKS)),estimates]),axis=1)
            loss = full[winner]-full.min()
            point = np.flatnonzero((CHOICES==pick).all(axis=1)).item()
            assert np.flatnonzero(loss>0.).tolist()==[point]
            np.testing.assert_allclose((law@loss)/(reference@loss),law[point]/reference[point],atol=1e-12)
            masks_to_check += 1

    reversal_checks = 0
    for _ in range(32):
        groups = rng.dirichlet(np.ones(3),size=3)
        probabilities = groups[np.arange(3),CHOICES]
        reference = probabilities.prod(axis=-1)
        _, upper = exact_endpoints(probabilities)
        factor = float(np.max(upper/reference))
        eta = min(.9, .95/(factor-1.))
        cost = rng.normal(size=len(MASKS))
        worst = design_cost(-cost,reference)[0]
        direct = solve_capped(cost,reference,1.+eta)[0]
        reflected = (1.+eta)*reference-eta*worst
        np.testing.assert_array_less(-1e-12,reflected)
        np.testing.assert_allclose(direct@cost,reflected@cost,atol=2e-8,rtol=1e-8)
        reversal_checks += 1
    write(OUT/"native_risk_controls.json",dict(endpoint_comparisons=checks, lifts_checked=lifted_checks,
          unbounded_ceiling_checks=checks//2, max_endpoint_error=maximum_error,
          max_unbounded_error=ceiling_error, one_wrong_mask_squared_loss_checks=masks_to_check,
          reflected_optimum_checks=reversal_checks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("controls","weather","stats"))
    mode = parser.parse_args().mode
    config = json.loads(LOCK.read_text())
    if mode == "controls":
        controls()
    elif mode == "weather":
        weather(config)
    else:
        with ROWS.open() as stream:
            summarize(list(csv.DictReader(stream)),config)


if __name__ == "__main__":
    main()
