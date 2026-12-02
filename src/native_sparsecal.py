"""Calibrate buffered audit stopping with whole or partially verified units."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from hashlib import sha256
from itertools import combinations, permutations
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from native_exchange_physical import REDUCED
from native_stop import (
    BLOCK_BITS, ERR_TOL, FULL, MASKS, confidence_and_error, estimates, path,
    physical_case, split_rank, system, weather_case, write,
)
from native_triplet import FIT, OLD
from ndbc_deployment import ROOT, fetch
from twin_native_noise import ARCHIVE, FIT as GAS_FIT, digest, members

CONFIG = Path("configs/icml/native_sparsecal.json")
OUT = Path("results/icml")
METHODS = ("full9", "half19", "full19", "band9", "source", "fallback")


def layers(width):
    """Immediate predecessors grouped by subset size."""
    hierarchy = []
    for size in range(1,width+1):
        rows = [tuple(1<<i for i in choice) for choice in combinations(range(width),size)]
        masks = np.array([sum(row) for row in rows],dtype=int)
        hierarchy.append((masks,masks[:,None]-np.asarray(rows)))
    return hierarchy


SUBSET_LAYERS = layers(len(BLOCK_BITS))


def bottleneck(confidence,hierarchy):
    prefix = np.zeros_like(confidence)
    prefix[:,0] = -np.inf
    for states,pred in hierarchy:
        prefix[:,states] = np.min(np.maximum(prefix[:,pred],confidence[:,pred]),axis=2)
    return prefix


def evaluate(issued,anchor,target,transform):
    portions = []
    for start in range(0,len(anchor),24):
        s = slice(start,start+24)
        predicted,variance = estimates(issued[s],anchor[s],target[s],transform)
        full = ((target[s,:,None]-issued[s])**2).mean(axis=1)
        labels,confidence,regret,upper,_,band,_ = confidence_and_error(predicted,variance,full)
        reachable = confidence>bottleneck(confidence,SUBSET_LAYERS)
        wrong = regret[:,:FULL]>ERR_TOL
        score = np.where(wrong&reachable[:,:FULL],confidence[:,:FULL],0.).max(axis=1)
        np.testing.assert_array_less(score-upper,1e-12)
        visit = path(labels,variance)
        c = np.take_along_axis(confidence,visit,axis=1)
        err = np.take_along_axis(regret,visit,axis=1)
        portions.append((c,err,score,band))
    return tuple(np.concatenate([r[i] for r in portions],axis=0) for i in range(4))


def weather_job(task):
    return weather_case(*task,evaluate)


def gas_job(task):
    return physical_case(*task,evaluate)


def weather(cfg):
    fit,old = [json.loads(path.read_text()) for path in (FIT,OLD)]
    transform = system(np.asarray(old["moments"]["covariance"])[:18,:18])
    keys = cfg["weather"]
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        files = list(pool.map(fetch,keys))
    jobs = [(key,raw,fit,old,transform,"enrolled") for key,raw in zip(keys,files,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(weather_job,jobs))


def physical(cfg,*,boards=None,conditions=None):
    full,reduced = [json.loads(path.read_text()) for path in (GAS_FIT,REDUCED)]
    assert digest(ARCHIVE)==full["archive_sha256"]
    ids = cfg["gas_coordinates"]
    transform = system(np.asarray(full["moments"]["covariance"])[np.ix_(ids,ids)])
    with ZipFile(ARCHIVE) as archive:
        manifest = members(archive)
    if boards is None:
        boards = (cfg["gas_board"],)
    jobs = [(board,condition,member,full,reduced,ids,transform,"enrolled")
            for (board,condition,_),member in sorted(manifest.items())
            if board in boards and (conditions is None or condition in conditions)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(gas_job,jobs))


def unit_order(cfg,domain):
    return [f"{site}-{year}" for _,site,year in cfg["weather"]] if domain=="weather" else cfg["physical"]


def selected_windows(size,fraction,seed,unit):
    stable = int.from_bytes(sha256(f"{seed}/{unit}".encode()).digest()[:8],"big")
    rng = np.random.default_rng(stable)
    return np.sort(rng.choice(size,math.ceil(size*fraction),replace=False))


def group_rows(rows,domain,cfg):
    rows_by_unit = {}
    for row in rows:
        if int(row["windows"]):
            rows_by_unit.setdefault(row["unit"],[]).append(row)
    order = [unit for unit in unit_order(cfg,domain) if unit in rows_by_unit]
    return order,rows_by_unit


def thresholds(order,units,domain,cfg):
    def scores(key,limit):
        return [max(float(row[key]) for row in units[unit]) for unit in order[:limit]]
    small,large = cfg["calibration_sizes"]
    alpha,fraction = cfg["alpha"],cfg["fraction"]
    cutoffs = dict(full9=split_rank(scores("full_rank",small),alpha),
                   half19=split_rank(scores("partial_rank",large),alpha*fraction),
                   full19=split_rank(scores("full_rank",large),alpha),
                   band9=split_rank(scores("band_rank",small),alpha),
                   source=cfg["source_cutoffs"][domain])
    assert cutoffs["full9"]<=cutoffs["band9"]
    return cutoffs


def decisions(data,cuts):
    confidence,error,_,_ = data
    n = len(confidence)
    full = confidence.shape[1]-1
    result = {}
    for method in METHODS:
        if method=="fallback":
            last = np.full(n,full)
        else:
            can_stop = confidence>cuts[method]
            can_stop[:,-1] = True
            last = can_stop.argmax(axis=1)
        loss = error[np.arange(n),last]
        result.update({f"{method}_reads":int(2*last.sum()),
                       f"{method}_early":int(np.count_nonzero(last<full)),
                       f"{method}_wrong":int(np.count_nonzero(loss>ERR_TOL)),
                       f"{method}_regret":float(loss.sum())})
    return result


def replay(records,domain,cfg):
    rows = [{**row} if values is None else dict(
        **row,full_rank=float(values[2].max()),band_rank=float(values[3].max()),
        partial_rank=0.,partial_verified=0) for row,values in records]
    order,units = group_rows(rows,domain,cfg)
    sources = {row["source"]:values for row,values in records if values is not None}
    for unit in order[:max(cfg["calibration_sizes"])]:
        total = sum(int(row["windows"]) for row in units[unit])
        kept = selected_windows(total,cfg["fraction"],cfg["subsample_seed"],unit)
        offset = 0
        for row in units[unit]:
            count = int(row["windows"])
            mask = kept[(kept>=offset)&(kept<offset+count)]-offset
            if len(mask):
                row["partial_rank"] = float(sources[row["source"]][2][mask].max())
                row["partial_verified"] = len(mask)
            offset += count
    cutoffs = thresholds(order,units,domain,cfg)
    for unit in order[max(cfg["calibration_sizes"]):]:
        for row in units[unit]:
            row.update(decisions(sources[row["source"]],cutoffs))
    return rows


def summarize(rows,domain,cfg):
    order,units = group_rows(rows,domain,cfg)
    small,large = cfg["calibration_sizes"]
    assert len(order)>large
    tests = order[large:]
    cutoffs = thresholds(order,units,domain,cfg)
    tst = [row for u in tests for row in units[u]]
    test_windows = sum(int(row["windows"]) for row in tst)
    full_test = 18*test_windows
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    samples = rng.integers(len(tests),size=(50_000,len(tests)))
    outcomes = {}
    for method in METHODS:
        labels = small if method in ("full9","band9") else large if method in ("half19","full19") else 0
        cal = [row for unit in order[:labels] for row in units[unit]]
        cal_windows = sum(int(row["windows"]) for row in cal)
        verified = sum(int(row["partial_verified"]) for row in cal) if method=="half19" else cal_windows
        test_reads = sum(int(row[f"{method}_reads"]) for row in tst)
        unit_means = np.array([sum(int(r[f"{method}_reads"]) for r in units[u])
                               /sum(int(r["windows"]) for r in units[u]) for u in tests])
        cal_reads = 18*verified
        service_cal = 18*cal_windows
        observed = test_reads/test_windows
        outcomes[method] = dict(test_unit_mean_reads=float(unit_means.mean()),test_scalar_reads=test_reads,
            test_saving=float(1.-unit_means.mean()/18.),
            test_saving_interval=np.quantile(1.-unit_means[samples].mean(axis=1)/18.,[.025,.975]).tolist(),
            test_error_units=sum(any(int(r[f"{method}_wrong"]) for r in units[u]) for u in tests),
            test_error_windows=sum(int(r[f"{method}_wrong"]) for r in tst),
            test_early_windows=sum(int(r[f"{method}_early"]) for r in tst),
            test_mean_regret=sum(float(r[f"{method}_regret"]) for r in tst)/test_windows,
            calibration_units=labels,calibration_windows=cal_windows,verified_calibration_windows=verified,
            extra_pilot_scalar_reads=cal_reads,calibration_if_also_served_scalar_reads=service_cal,
            served_fleet_saving=(full_test-test_reads)/(full_test+service_cal),
            extra_pilot_saving=(full_test-test_reads-cal_reads)/full_test,
            break_even_windows=(math.ceil(cal_reads/(18.-observed)) if cal_reads and observed<18. else None))
    winner = outcomes["full9"]
    passed = (len(tests)>=12 and winner["served_fleet_saving"]>=.15 and
              winner["test_error_units"]/len(tests)<=cfg["alpha"] and winner["test_saving_interval"][0]>0.)
    evidence = {unit:dict(windows=sum(int(r["windows"]) for r in units[unit]),
                          selected=sum(int(r["partial_verified"]) for r in units[unit]),
                          complete_score=max(float(r["full_rank"]) for r in units[unit]),
                          verified_score=max(float(r["partial_rank"]) for r in units[unit]))
                for unit in order[:large]}
    write(OUT/f"native_sparsecal_{domain}.json",dict(
        domain=domain,eligible=len(order),common_test_units=len(tests),test_windows=test_windows,
        cutoffs={key:value if np.isfinite(value) else None for key,value in cutoffs.items()},
        outcomes=outcomes,primary_criterion_met=passed,calibration_evidence=evidence,
        test_unit_order=tests,exclusions={r["source"]:r["exclusion"] for r in rows if not int(r["windows"])}))


def grouped_arrays(records,domain,cfg):
    by_unit = {}
    for row,data in records:
        if data is not None:
            by_unit.setdefault(row["unit"],[]).append(data)
    return {unit:tuple(np.concatenate([part[i] for part in by_unit[unit]],axis=0) for i in range(4))
            for unit in unit_order(cfg,domain) if unit in by_unit}


def maximum_distribution(values,n):
    """Distribution of a uniformly drawn sample maximum without replacement."""
    support,counts = np.unique(values,return_counts=True)
    cumulative = np.cumsum(counts)
    total = math.comb(len(values),n)
    cdf = np.array([math.comb(k,n)/total if k>=n else 0. for k in cumulative])
    return support,np.diff(cdf,prepend=0.)


def terminal(data,levels):
    confidence,regret,*_ = data
    at = confidence[:,None]>levels[None,:,None]
    at[:,:,-1] = True
    stops = at.argmax(axis=2)
    loss = regret[np.arange(len(confidence))[:,None],stops]
    return 2*stops.mean(axis=0),np.any(loss>ERR_TOL,axis=0)


def expected_randomization(units,score_slot,calibration_size,reserve):
    data = list(units.values())
    ranks = np.array([row[score_slot].max() for row in data])
    window_counts = np.array([len(row[0]) for row in data])
    n = len(units)
    reads_by_unit,wrong_by_unit,violations = [],[],[]
    for i,arrays in enumerate(data):
        levels,probability = maximum_distribution(np.delete(ranks,i),calibration_size)
        reads,wrong = terminal(arrays,levels)
        reads_by_unit.append(float(reads@probability))
        wrong_by_unit.append(float(wrong@probability))
        violations.append(float((ranks[i]>levels)@probability))
    assert np.mean(wrong_by_unit)<=np.mean(violations)+1e-12
    assert np.mean(violations)<=1./(calibration_size+1)+1e-12
    expected_test_reads = (n-reserve)/n*(window_counts@reads_by_unit)
    expected_full_test = (n-reserve)/n*18.*window_counts.sum()
    expected_cal = calibration_size/n*18.*window_counts.sum()
    return dict(eligible_units=n,expected_test_unit_mean_reads=float(np.mean(reads_by_unit)),
                expected_probability_wrong_unit=float(np.mean(wrong_by_unit)),
                expected_probability_score_above_threshold=float(np.mean(violations)),
                expected_test_scalars=float(expected_test_reads),
                expected_calibration_scalars=float(expected_cal),
                ratio_of_expected_fleet_saving=float((expected_full_test-expected_test_reads)
                                                     /(expected_full_test+expected_cal)),
                ratio_of_expected_extra_pilot_saving=float((expected_full_test-expected_test_reads-expected_cal)
                                                           /expected_full_test))


def diagnostic(cfg):
    report = {}
    small,large = cfg["calibration_sizes"]
    for domain,driver in (("weather",weather),("physical",physical)):
        units = grouped_arrays(driver(cfg),domain,cfg)
        report[domain] = {method:expected_randomization(units,slot,small,large)
                          for method,slot in (("full9",2),("band9",3))}
        if domain=="physical":
            calibration = set(list(units)[:small])
            earlier = grouped_arrays(physical(cfg,boards=(3,4),conditions=calibration),domain,cfg)
            assert set(earlier)==calibration
            q = split_rank([row[2].max() for row in earlier.values()],cfg["alpha"])
            targets = list(units)[large:]
            average,errors,window_counts = [],[],[]
            for unit in targets:
                reads,wrong = terminal(units[unit],np.array([q]))
                average.append(float(reads[0]))
                errors.append(bool(wrong[0]))
                window_counts.append(len(units[unit][0]))
            old_split = json.loads(Path("configs/icml/native_stop.json").read_text())
            report[domain]["matched_donor_transfer"] = dict(
                boards=[3,4],conditions=sorted(calibration),cutoff=q,observed_wrong_test_units=sum(errors),
                test_units=len(targets),unit_mean_reads=float(np.mean(average)),
                test_scalar_saving=float(1.-np.average(average,weights=window_counts)/18.),
                original_source_calibration_conditions_in_common_test=len(
                    set(targets)&set(old_split["physical"]["calibration"])))
    write(OUT/"native_sparsecal_diagnostics.json",report)


def controls():
    checked = 0
    for size in range(2,10):
        total = range(size)
        for n in range(1,size+1):
            subsets = list(combinations(total,n))
            for marked in range(1,size+1):
                no_hit = sum(all(value>=marked for value in values) for values in subsets)
                misses = math.comb(size-marked,n) if size-marked>=n else 0
                assert no_hit==misses
                if marked==1:
                    assert (len(subsets)-no_hit)*size==n*len(subsets)
                checked += 1
    rng = np.random.default_rng(72129)
    layers4 = layers(4)
    compared = 0
    for _ in range(32):
        confidence = rng.uniform(0.,1.,size=16)
        exact = bottleneck(confidence[None],layers4)[0]
        for state in range(1,16):
            active = [1<<i for i in range(4) if state&(1<<i)]
            expected = min(max(confidence[k] for k in [0,*np.cumsum(seq)[:-1]])
                           for seq in permutations(active))
            assert exact[state]==expected
            compared += 1
    write(OUT/"native_sparsecal_controls.json",dict(hypergeometric_comparisons=checked,
          correct_worst_case_singleton_detection=True,subset_bottleneck_comparisons=compared,
          required_dense_units=9,required_half_verified_units=19))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("controls","weather","physical","stats","diagnostic"))
    mode = parser.parse_args().mode
    cfg = json.loads(CONFIG.read_text())
    if mode=="controls":
        controls()
        return
    if mode=="stats":
        for domain in ("weather","physical"):
            with (OUT/f"native_sparsecal_{domain}_files.csv").open() as f:
                summarize(list(csv.DictReader(f)),domain,cfg)
        return
    if mode=="diagnostic":
        diagnostic(cfg)
        return
    for name,digest_value in cfg["parent_locks"].items():
        assert sha256((Path("configs/icml")/name).read_bytes()).hexdigest()==digest_value,name
    records = (weather if mode=="weather" else physical)(cfg)
    rows = replay(records,mode,cfg)
    with (OUT/f"native_sparsecal_{mode}_files.csv").open("w",newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,mode,cfg)


if __name__=="__main__":
    main()
