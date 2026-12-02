"""Recalibrate chronological audit decisions within a new cohort and charge the pilot."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from functools import partial
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from native_chrono import STAGES, SUBSETS, evaluate
from native_exchange_physical import REDUCED
from native_stop import ERR_TOL, physical_case, split_rank, system, weather_case, write
from native_triplet import FIT, OLD
from ndbc_deployment import ROOT, fetch
from twin_native_noise import ARCHIVE, FIT as GAS_FIT, digest, members

LOCK = Path("configs/icml/native_recal.json")
OUT = Path("results/icml")
METHODS = ("target9","target18","source","full")
BOX = ("box_exact","box_tolerance")


def box_regrets(issued,target,low,high):
    """Return exact worst regret for each model at every chronological prefix."""
    nread = issued.shape[1]
    assert nread==18
    coefs = -2.*(issued[...,None]-issued[...,None,:])/nread
    known = ((issued[...,None]**2-issued[...,None,:]**2)/nread).sum(axis=1)
    observed = coefs*target[...,None,None]
    missing = np.maximum(coefs*low[None,:,None,None],coefs*high[None,:,None,None])
    gaps = np.stack([known+observed[:,:3*t].sum(axis=1)+missing[:,3*t:].sum(axis=1) for t in STAGES],axis=1)
    return gaps.max(axis=-1)


def evaluate_domain(issued,anchor,target,transform,bounds=None,levels=()):
    margin,regret,scores = evaluate(issued,anchor,target,transform)
    evidence = {}
    if bounds is not None:
        low,high = bounds
        assert np.all((target>=low)&(target<=high))
        robust = box_regrets(issued,target,low,high)
        options = robust.argmin(axis=-1)
        safe = robust.min(axis=-1)
        full = ((target[...,None]-issued)**2).mean(axis=1)
        stage_regret = np.take_along_axis(full,options,axis=1)-full.min(axis=1)[:,None]
        np.testing.assert_array_less(stage_regret-safe,2e-11)
        np.testing.assert_array_less(stage_regret[:,-1],ERR_TOL)
        for label,tolerance in zip(BOX,levels,strict=True):
            passed = safe<=tolerance+ERR_TOL
            passed[:,-1] = True
            last = passed.argmax(axis=1)
            losses = stage_regret[np.arange(len(target)),last]
            np.testing.assert_array_less(losses,tolerance+2*ERR_TOL)
            evidence[label] = (last,losses)
    return margin,regret,scores["record"],evidence


def weather_job(task):
    key,path,fit,old,transform,bounds,levels = task
    fn = partial(evaluate_domain,bounds=bounds,levels=levels)
    return weather_case(key,path,fit,old,transform,"enrolled",fn)


def gas_job(task):
    return physical_case(*task,evaluate_domain)


def weather(cfg):
    fit,old = [json.loads(path.read_text()) for path in (FIT,OLD)]
    transform = system(np.asarray(old["moments"]["covariance"])[:18,:18],SUBSETS)
    bounds = np.tile((np.asarray(cfg["raw_bounds"])-cfg["raw_center"])/cfg["raw_scale"],(1,6))
    ids = cfg["weather"]
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch,ids))
    tasks = [(key,path,fit,old,transform,bounds,cfg["box_regret_levels"])
             for key,path in zip(ids,paths,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(weather_job,tasks))


def physical(cfg):
    full,reduced = [json.loads(path.read_text()) for path in (GAS_FIT,REDUCED)]
    assert digest(ARCHIVE)==full["archive_sha256"]
    ids = cfg["gas_coordinates"]
    transform = system(np.asarray(full["moments"]["covariance"])[np.ix_(ids,ids)],SUBSETS)
    with ZipFile(ARCHIVE) as archive:
        manifest = members(archive)
    tasks = [(board,condition,member,full,reduced,ids,transform,"enrolled")
             for (board,condition,_),member in sorted(manifest.items()) if board==cfg["gas_board"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(gas_job,tasks))


def unit_order(cfg,domain):
    return [f"{site}-{year}" for _,site,year in cfg["weather"]] if domain=="weather" else cfg["physical"]


def calibrate(rows,domain,cfg):
    rank_scores = {}
    for row in rows:
        if int(row["windows"]):
            unit = row["unit"]
            rank_scores[unit] = max(rank_scores.get(unit,0.),float(row["record_rank"]))
    order = [unit for unit in unit_order(cfg,domain) if unit in rank_scores]
    cutoffs = {f"target{k}":split_rank([rank_scores[u] for u in order[:k]],cfg["alpha"]) if len(order)>=k
               else np.inf for k in cfg["calibration_sizes"]}
    cutoffs["source"] = cfg["source_cutoffs"][domain]
    n = max(cfg["calibration_sizes"])
    low_rank = math.floor((n+1)*(1.-cfg["alpha"]))
    cutoffs["target18_rank_lower"] = (float(np.sort([rank_scores[u] for u in order[:n]])[low_rank-1])
                                       if len(order)>=n else np.inf)
    return order,cutoffs,rank_scores


def decisions(data,cuts):
    margin,regret,_,box = data
    out = {**box}
    for method in (*METHODS,"target18_rank_lower"):
        if method=="full":
            last = np.full(len(margin),STAGES[-1])
        else:
            passes = margin>cuts[method]
            passes[:,-1] = True
            last = passes.argmax(axis=1)
        out[method] = (last,regret[np.arange(len(regret)),last])
    values = {}
    for label,(stage,loss) in out.items():
        values[f"{label}_reads"] = int(3*stage.sum())
        values[f"{label}_earlies"] = int(np.count_nonzero(stage<STAGES[-1]))
        values[f"{label}_wrong"] = int(np.count_nonzero(loss>ERR_TOL))
        values[f"{label}_regret"] = float(loss.sum())
    return values


def replay(data,domain,cfg):
    rows = [{**row,"record_rank":float(values[2].max())} if values is not None else row
            for row,values in data]
    order,cuts,_ = calibrate(rows,domain,cfg)
    reserve = max(cfg["calibration_sizes"])
    test = set(order[reserve:])
    for row,(_,values) in zip(rows,data,strict=True):
        if row["unit"] in test and values is not None:
            row.update(decisions(values,cuts))
    return rows


def summarize(rows,domain,cfg):
    order,cuts,ranks = calibrate(rows,domain,cfg)
    start = max(cfg["calibration_sizes"])
    test = order[start:]
    methods = (*METHODS,*BOX) if domain=="weather" else METHODS
    per_unit = {unit:[r for r in rows if r["unit"]==unit and int(r["windows"])] for unit in order}
    test_windows = sum(int(row["windows"]) for unit in test for row in per_unit[unit])
    reference = 18*test_windows
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = rng.integers(len(test),size=(50_000,len(test)))
    outcomes = {}
    for method in methods:
        client_units = np.array([sum(float(row[f"{method}_reads"]) for row in per_unit[unit])
                        /sum(int(row["windows"]) for row in per_unit[unit]) for unit in test])
        test_reads = sum(int(row[f"{method}_reads"]) for unit in test for row in per_unit[unit])
        wrong_units = sum(any(int(row[f"{method}_wrong"]) for row in per_unit[unit]) for unit in test)
        wrong_windows = sum(int(row[f"{method}_wrong"]) for unit in test for row in per_unit[unit])
        m = int(method[len("target"):]) if method.startswith("target") else 0
        calibration_windows = sum(int(row["windows"]) for unit in order[:m] for row in per_unit[unit])
        cost = 18*calibration_windows
        fleet = reference+cost
        observed_per_window = test_reads/test_windows
        outcomes[method] = dict(test_unit_mean_reads=float(client_units.mean()),test_reads=test_reads,
           test_unit_read_saving=float(1.-client_units.mean()/18.),
           test_unit_read_saving_interval=np.quantile(1.-client_units[draws].mean(axis=1)/18.,[.025,.975]).tolist(),
           test_window_mean_reads=observed_per_window,wrong_units=wrong_units,wrong_windows=wrong_windows,
           early_windows=sum(int(row[f"{method}_earlies"]) for unit in test for row in per_unit[unit]),
           test_total_regret=sum(float(row[f"{method}_regret"]) for unit in test for row in per_unit[unit]),
           calibration_windows=calibration_windows,calibration_reads=cost,
           fleet_reference_reads=fleet,fleet_saving=(reference-test_reads)/fleet,
           extra_pilot_saving=(reference-test_reads-cost)/reference,
           break_even_target_windows=(math.ceil(cost/(18.-observed_per_window))
                                     if cost and observed_per_window<18. else None))
    n_large = max(cfg["calibration_sizes"])
    intended_rank = (n_large+1)*(1.-cfg["alpha"])
    weight_upper = intended_rank-math.floor(intended_rank)
    lower_windows = sum(int(row["target18_rank_lower_wrong"]) for unit in test for row in per_unit[unit])
    lower_units = sum(any(int(row["target18_rank_lower_wrong"]) for row in per_unit[unit]) for unit in test)
    lower_reads = sum(int(row["target18_rank_lower_reads"]) for unit in test for row in per_unit[unit])
    lower_means = [sum(int(row["target18_rank_lower_reads"]) for row in per_unit[unit])
                   /sum(int(row["windows"]) for row in per_unit[unit]) for unit in test]
    upper = outcomes["target18"]
    expected_reads = weight_upper*upper["test_reads"]+(1.-weight_upper)*lower_reads
    matched = dict(upper_rank_probability=weight_upper,lower_rank_wrong_units=lower_units,
                   expected_wrong_units=weight_upper*upper["wrong_units"]+(1.-weight_upper)*lower_units,
                   expected_wrong_windows=weight_upper*upper["wrong_windows"]+(1.-weight_upper)*lower_windows,
                   expected_mean_reads=float(weight_upper*upper["test_unit_mean_reads"]
                                             +(1.-weight_upper)*np.mean(lower_means)),
                   expected_fleet_saving=(reference-expected_reads)/upper["fleet_reference_reads"],
                   expected_extra_pilot_saving=(reference-expected_reads-upper["calibration_reads"])/reference)
    primary = outcomes["target9"]
    pass_gate = (len(test)>=12 and primary["test_unit_read_saving"]>=.10
                 and primary["test_unit_read_saving_interval"][0]>0.
                 and primary["wrong_units"]/len(test)<=cfg["alpha"] and primary["fleet_saving"]>=.05)
    result = dict(domain=domain,eligible_units=len(order),test_units=len(test),test_windows=test_windows,
                  prior_domain_cutoff=cuts["source"],cutoffs={k:v if np.isfinite(v) else None for k,v in cuts.items()},
                  methods=outcomes,posthoc_rank_matched_target18=matched,primary_criterion_met=pass_gate,eligible_priority_order=order,unit_record_scores=ranks,
                  exclusions={r["source"]:r["exclusion"] for r in rows if not int(r["windows"])})
    write(OUT/f"native_recal_{domain}.json",result)


def controls():
    rng = np.random.default_rng(93301)
    max_error = 0.
    cases = 0
    for _ in range(24):
        low,high = np.sort(rng.normal(size=(2,18)),axis=0)
        target = rng.uniform(low,high)
        issued = rng.normal(size=(18,3))
        exact = box_regrets(issued[None],target[None],low,high)[0]
        for stage in (3,4,5,6):
            remaining = 18-3*stage
            corners = np.array(list(product((False,True),repeat=remaining)),dtype=bool)
            extensions = np.broadcast_to(target,(len(corners),len(target))).copy()
            extensions[:,3*stage:] = np.where(corners,high[3*stage:],low[3*stage:])
            scores = ((extensions[...,None]-issued)**2).mean(axis=1)
            tested = (scores-scores.min(axis=1)[:,None]).max(axis=0)
            max_error = max(max_error,float(np.max(np.abs(tested-exact[stage]))))
            np.testing.assert_allclose(tested,exact[stage],atol=5e-13,rtol=0.)
            cases += 1
    write(OUT/"native_recal_controls.json",dict(vertex_comparisons=cases,max_absolute_error=max_error,
          synthetic_boxes=24,maximum_vertices_per_comparison=512))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("controls","weather","physical","stats"))
    mode = parser.parse_args().mode
    cfg = json.loads(LOCK.read_text())
    if mode=="controls":
        controls()
        return
    if mode=="stats":
        for domain in ("weather","physical"):
            with (OUT/f"native_recal_{domain}_files.csv").open() as f:
                summarize(list(csv.DictReader(f)),domain,cfg)
        return
    for name,expected in cfg["parent_locks"].items():
        assert sha256((Path("configs/icml")/name).read_bytes()).hexdigest()==expected,name
    records = (weather if mode=="weather" else physical)(cfg)
    rows = replay(records,mode,cfg)
    with (OUT/f"native_recal_{mode}_files.csv").open("w",newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,mode,cfg)


if __name__=="__main__":
    main()
