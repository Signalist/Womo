"""Replay confidence-record stopping without retrieving future or past times."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from native_exchange_physical import REDUCED
from native_report_physical import LOCK as GAS_LOCK
from native_stop import ERR_TOL, confidence_and_error, estimates, physical_case, split_rank, system, weather_case, write
from native_triplet import FIT, OLD
from ndbc_deployment import ROOT, fetch
from twin_native_noise import ARCHIVE, FIT as GAS_FIT, digest, members

CONFIG = Path("configs/icml/native_chrono.json")
OUT = Path("results/icml")
STAGES = np.arange(7)
SUBSETS = [np.arange(3*t) for t in STAGES]
METHODS = ("record", "direct", "winner_bands", "bands", "fixed", "full")


def record_scores(confidence,wrong):
    prior = np.concatenate([np.full((len(confidence),1),-np.inf),
                            np.maximum.accumulate(confidence[:,:-1],axis=1)],axis=1)
    record = confidence>prior
    return np.max(np.where(record&wrong,confidence,0.),axis=1)


def evaluate(issued,anchor,target,transform):
    predicted,variance = estimates(issued,anchor,target,transform)
    full = ((target[...,None]-issued)**2).mean(axis=1)
    _,margin,regret,direct,band,winner_band,_ = confidence_and_error(predicted,variance,full,final=STAGES[-1])
    wrong = regret[:,:-1]>ERR_TOL
    record = record_scores(margin[:,:-1],wrong)
    fixed = np.max(np.where(wrong,STAGES[1:],0),axis=1)
    np.testing.assert_array_less(record-direct,1e-12)
    return margin,regret,dict(record=record,direct=direct,winner_bands=winner_band,bands=band,fixed=fixed)


def source_row(row,data):
    if data is None:
        return row,None
    margin,regret,scores = data
    evidence = {f"rank_{method}":float(values.max()) for method,values in scores.items()}
    evidence["narrowed_error_envelope_windows"] = int(np.count_nonzero(scores["record"]<scores["direct"]))
    return {**row,**evidence},(margin,regret)


def weather_job(task):
    return source_row(*weather_case(*task,evaluate))


def gas_job(task):
    return source_row(*physical_case(*task,evaluate))


def weather(config):
    fit,old = [json.loads(path.read_text()) for path in (FIT,OLD)]
    transform = system(np.asarray(old["moments"]["covariance"])[:18,:18],SUBSETS)
    keys = [(key,split) for split,items in config["weather"].items() for key in items]
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch,[key for key,_ in keys]))
    tasks = [(key,path,fit,old,transform,split) for (key,split),path in zip(keys,paths,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(weather_job,tasks))


def physical(config):
    prior = json.loads(GAS_LOCK.read_text())
    full,reduced = [json.loads(path.read_text()) for path in (GAS_FIT,REDUCED)]
    assert digest(ARCHIVE)==full["archive_sha256"]
    ids = config["gas_coordinates"]
    transform = system(np.asarray(full["moments"]["covariance"])[np.ix_(ids,ids)],SUBSETS)
    lookup = {group:split for split,groups in config["physical"].items() for group in groups}
    with ZipFile(ARCHIVE) as archive:
        manifest = members(archive)
    tasks = []
    for (board,condition,_),member in sorted(manifest.items()):
        role = lookup[condition]
        if board in prior["test_boards"] and board in config["physical_boards"][role]:
            tasks.append((board,condition,member,full,reduced,ids,transform,role))
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(gas_job,tasks))


def thresholds(rows,alpha):
    eligible = [row for row in rows if row["split"]=="calibration" and int(row["windows"])]
    by_unit = {}
    for row in eligible:
        unit = by_unit.setdefault(row["unit"],{})
        for method in METHODS[:-1]:
            unit[method] = max(unit.get(method,0.),float(row[f"rank_{method}"]))
    cutoffs = {method:split_rank([row[method] for row in by_unit.values()],alpha)
               for method in METHODS[:-1]}
    assert cutoffs["record"]<=cutoffs["direct"]<=cutoffs["winner_bands"]<=cutoffs["bands"]
    return cutoffs,by_unit


def stop(data,cuts):
    margin,regret = data
    rows = {}
    n = len(regret)
    ends = {}
    for method in METHODS:
        if method=="full":
            last = np.full(n,STAGES[-1])
        elif method=="fixed":
            last = np.full(n,int(min(cuts[method],STAGES[-1])))
        else:
            passes = margin>cuts[method]
            passes[:,-1] = True
            last = passes.argmax(axis=1)
        ends[method] = last
        losses = regret[np.arange(n),last]
        wrong = (last<STAGES[-1])&(losses>ERR_TOL)
        rows.update({f"{method}_reads":float(last.mean()*3.),
                     f"{method}_early":float(np.mean(last<STAGES[-1])),
                     f"{method}_regret":float(losses.mean()),
                     f"{method}_wrong_windows":int(wrong.sum())})
    for method in ("direct","winner_bands","bands"):
        np.testing.assert_array_less(ends["record"],ends[method]+1)
    return rows


def summarize(rows,domain,config,*,diagnostic=False):
    cutoffs,calibration = thresholds(rows,config["alpha"])
    grouped = {}
    for row in rows:
        if row["split"]=="test" and int(row["windows"]):
            grouped.setdefault(row["unit"],[]).append(row)
    units = [grouped[k] for k in sorted(grouped)]
    keys = [f"{method}_{measure}" for method in METHODS for measure in ("reads","early","regret")]

    def group_means(unit):
        boards = sorted({int(r["board"]) for r in unit})
        return np.mean([np.mean([[float(r[key]) for key in keys] for r in unit if int(r["board"])==b],axis=0)
                        for b in boards],axis=0)

    means = np.stack([group_means(unit) for unit in units])
    val = dict(zip(keys,means.mean(axis=0).tolist()))
    rng = np.random.default_rng(config["bootstrap_seed"])
    sample = means[rng.integers(len(units),size=(50_000,len(units)))].mean(axis=1)
    compare = {}
    for method in METHODS[1:]:
        ref = sample[:,keys.index(f"{method}_reads")]
        usable = ref>0.
        ratio = val["record_reads"]/val[f"{method}_reads"] if val[f"{method}_reads"] else None
        compare[method] = dict(ratio=ratio,interval=np.quantile(sample[usable,0]/ref[usable],[.025,.975]).tolist()
                               if np.any(usable) else None)
    wrong_units = {method:sum(any(int(r[f"{method}_wrong_windows"]) for r in group)
                              for group in units) for method in METHODS}
    wrong_windows = {method:sum(int(r[f"{method}_wrong_windows"]) for group in units
                                for r in group) for method in METHODS}
    possible_wrong_units = sum(any(float(r["rank_record"])>cutoffs["record"] for r in group) for group in units)
    narrower = sum(int(r["narrowed_error_envelope_windows"]) for group in units for r in group)
    band = compare["winner_bands"]
    gate = (min(len(units),len(calibration))>=12 and band["ratio"] is not None and band["interval"] is not None
            and band["ratio"]<=.95 and band["interval"][-1]<1.
            and val["record_reads"]<=.85*val["full_reads"]
            and wrong_units["record"]/len(units)<=config["alpha"])
    result = dict(
        domain=domain,alpha=config["alpha"],calibration_units=len(calibration),test_units=len(units),
        test_windows=sum(int(row["windows"]) for g in units for row in g),
        cutoffs={k:v if np.isfinite(v) else None for k,v in cutoffs.items()},
        calibration_rank=math.ceil((len(calibration)+1)*(1.-config["alpha"])),
        pooled=val,wrong_early_stop_units=wrong_units,wrong_early_stop_windows=wrong_windows,
        read_ratios=compare,primary_criterion_met=gate,calibration_unit_scores=calibration,
        posthoc_same_domain=diagnostic,test_units_with_any_reachable_error_above_cutoff=possible_wrong_units,
        test_windows_with_narrower_error_envelope=narrower,
        excluded={r["source"]:r["exclusion"] for r in rows if not int(r["windows"])},
    )
    suffix = "_same_domain" if diagnostic else ""
    write(OUT/f"native_chrono_{domain}{suffix}.json",result)


def bottlenecks(confidence):
    """Least previous confidence maximum over all paths to each subset."""
    answer = np.full(confidence.shape,np.inf)
    answer[0] = -np.inf
    universe = range((len(confidence)-1).bit_length())
    for state in range(1,len(confidence)):
        parents = [state^(1<<i) for i in universe if state&(1<<i)]
        answer[state] = min(max(answer[parent],confidence[parent]) for parent in parents)
    return answer


def controls():
    rng = np.random.default_rng(93744)
    for _ in range(32):
        confidence = rng.integers(8,size=16).astype(float)
        fast = bottlenecks(confidence)
        for state in range(1,16):
            selected = [1<<i for i in range(4) if state&(1<<i)]
            direct = min(max(confidence[k] for k in [0,*np.cumsum(perm).tolist()[:-1]])
                         for perm in permutations(selected))
            assert fast[state]==direct
        wrong = rng.integers(2,size=16).astype(bool)
        wrong[-1] = False
        score = np.max(np.where(wrong&(confidence>fast),confidence,0.))
        bad_thresholds = []
        for tau in np.arange(0,8,.5):
            any_bad = False
            for perm in permutations((1,2,4,8)):
                route = np.r_[0,np.cumsum(perm)]
                ends = route[(confidence[route]>tau)|(route==15)]
                any_bad |= bool(wrong[ends[0]])
            if any_bad:
                bad_thresholds.append(tau)
        inferred_cutoff = max(bad_thresholds)+.5 if bad_thresholds else 0.
        assert inferred_cutoff==score
    synthetic = record_scores(np.array([[.7,.6,.5]]),np.array([[False,True,False]]))
    np.testing.assert_array_equal(synthetic,[0.])
    n = 16
    a = rng.normal(size=(18,18))
    transform = system(a@a.T+np.eye(18),SUBSETS)
    issued = rng.normal(size=(n,18,3))
    anchor,target = rng.normal(size=(2,n,18))
    old,_ = estimates(issued,anchor,target,transform)
    for t in STAGES[:-1]:
        changed = target.copy()
        changed[:,3*t:] = rng.normal(size=(n,18-3*t))
        new,_ = estimates(issued,anchor,changed,transform)
        np.testing.assert_array_equal(old[:,:t+1],new[:,:t+1])
    write(OUT/"native_chrono_controls.json",dict(graph_bottleneck_checks=480,explicit_threshold_path_checks=12_288,
          masked_chronological_prefix_checks=96,nonrecord_wrong_confidence_ignored=.6))


def replay(records,config):
    cuts,_ = thresholds([row for row,_ in records],config["alpha"])
    return [{**row,**stop(data,cuts)} if data is not None else row for row,data in records]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("controls","weather","physical","diagnostic","stats"))
    mode = parser.parse_args().mode
    cfg = json.loads(CONFIG.read_text())
    if mode=="controls":
        controls()
        return
    if mode=="stats":
        for task in ("weather","physical"):
            with (OUT/f"native_chrono_{task}_files.csv").open() as f:
                summarize(list(csv.DictReader(f)),task,cfg)
        return
    for name,expected in cfg["parent_locks"].items():
        assert sha256((Path("configs/icml")/name).read_bytes()).hexdigest()==expected,name
    if mode=="diagnostic":
        prior = json.loads(Path("configs/icml/native_stop.json").read_text())
        matched = {**cfg,"weather":prior["weather"],"physical_boards":{"calibration":[3,4],"test":[3,4]}}
        for domain,driver in (("weather",weather),("physical",physical)):
            records = driver(matched)
            summarize(replay(records,matched),domain,matched,diagnostic=True)
        return
    records = (weather if mode=="weather" else physical)(cfg)
    rows = replay(records,cfg)
    with (OUT/f"native_chrono_{mode}_files.csv").open("w",newline="") as stream:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,mode,cfg)


if __name__=="__main__":
    main()
