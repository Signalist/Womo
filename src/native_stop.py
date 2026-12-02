"""Stop a sparse forecast audit using ranks of wrong-winner confidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from joint_decode_data import read_weather
from native_exchange_physical import REDUCED
from native_report_physical import LOCK as GAS_LOCK, prepare
from native_triplet import BASIS, FIT, OLD, forecasts
from ndbc_deployment import COLUMNS, ROOT, fetch
from twin_native_noise import ARCHIVE, FIT as GAS_FIT, digest, members, series

CONFIG = Path("configs/icml/native_stop.json")
OUT = Path("results/icml")
BLOCKS = np.arange(18).reshape(3,2,3).transpose(0,2,1).reshape(9,2)
BLOCK_BITS = 1 << np.arange(len(BLOCKS))
MASKS = np.arange(1 << len(BLOCKS))
FULL = int(MASKS[-1])
PAIR_LIST = np.array(list(combinations(range(3),2)))
INCIDENT = np.array([np.flatnonzero((PAIR_LIST==i).any(axis=1)) for i in range(3)])
PAIR_ID = np.zeros((3,3),dtype=int)
for i,(left,right) in enumerate(PAIR_LIST):
    PAIR_ID[left,right] = PAIR_ID[right,left] = i
PAIR_CONTRAST = BASIS[PAIR_LIST[:,1]]-BASIS[PAIR_LIST[:,0]]
METHODS = ("decision","bands","fixed","full")
SECONDARY = ("winner_bands","path_bands")
ERR_TOL = 1e-12


def system(moment, subsets=None):
    """Embed the conditional mean and covariance for each partial observation."""
    if subsets is None:
        subsets = [BLOCKS[(mask&BLOCK_BITS)!=0].ravel() for mask in MASKS]
    gain = np.zeros((len(subsets),18,18))
    covariance = np.empty_like(gain)
    covariance[0] = moment
    for mask,columns in enumerate(subsets[1:-1],1):
        gain[mask,columns] = np.linalg.solve(moment[np.ix_(columns,columns)],moment[columns])
        post = moment-moment[:,columns]@gain[mask,columns]
        covariance[mask] = (post+post.T)/2
    gain[-1] = np.eye(18)
    covariance[-1] = 0.
    return gain,covariance


def estimates(issued,anchor,target,transform):
    gain,covariance = transform
    coefs = -2.*(issued@BASIS)/18.
    offset = ((issued-anchor[...,None])**2).mean(axis=1)@BASIS
    fill = np.einsum("ni,sij->nsj",target-anchor,gain)
    predicted = (offset[:,None]+np.einsum("nsi,nio->nso",fill,coefs))@BASIS.T
    score_directions = coefs@PAIR_CONTRAST.T
    variances = np.einsum("nip,sij,njp->nsp",score_directions,covariance,score_directions,optimize=True)
    np.testing.assert_array_less(-2e-12,variances)
    return predicted,np.maximum(variances,0.)


def confidence_and_error(predict,variance,full,final=FULL):
    labels = predict.argmin(axis=2)
    winner_value = np.take_along_axis(predict,labels[...,None],axis=2)
    sd = np.sqrt(np.maximum(variance,1e-24))
    common_pairs = PAIR_ID[labels,:]
    band = np.take_along_axis(sd,common_pairs,axis=2)
    margin = (predict-winner_value)/band
    np.put_along_axis(margin,labels[...,None],np.inf,axis=2)
    confidence = margin.min(axis=2)
    true = np.take_along_axis(full,labels,axis=1)
    regret = true-full.min(axis=1)[:,None]
    wrong = regret>ERR_TOL
    observed = full[:,PAIR_LIST[:,1]]-full[:,PAIR_LIST[:,0]]
    point = predict[...,PAIR_LIST[:,1]]-predict[...,PAIR_LIST[:,0]]
    standard_error = np.abs(point-observed[:,None])/sd
    stop_score = np.where(wrong[:,:final],confidence[:,:final],0.).max(axis=1)
    band_scores = standard_error.max(axis=2)
    band_score = band_scores[:,:final].max(axis=1)
    sign = np.where(PAIR_LIST[common_pairs,0]==labels[...,None],1.,-1.)
    adverse_band = sign*np.take_along_axis((point-observed[:,None])/sd,common_pairs,axis=2)
    np.put_along_axis(adverse_band,labels[...,None],0.,axis=2)
    winner_band = adverse_band[:,:final].max(axis=(1,2))
    np.testing.assert_array_less(stop_score-winner_band,1e-10)
    np.testing.assert_array_less(winner_band-band_score,1e-10)
    np.testing.assert_array_less(regret[:,final],ERR_TOL)
    return labels,confidence,regret,stop_score,band_score,winner_band,band_scores


def path(labels,variance,block_bits=BLOCK_BITS):
    """Build a common acquisition path from current winning gaps and known variances."""
    n = len(labels)
    row = np.arange(n)
    visited = np.zeros((n,len(block_bits)+1),dtype=int)
    for step in range(len(block_bits)):
        state = visited[:,step]
        next_masks = state[:,None]|block_bits
        observed = (state[:,None]&block_bits)!=0
        pairs = INCIDENT[labels[row,state]]
        path_variance = variance[row[:,None,None],next_masks[...,None],pairs[:,None]].sum(axis=-1)
        costs = np.where(observed,np.inf,path_variance)
        visited[:,step+1] = next_masks[row,costs.argmin(axis=1)]
    np.testing.assert_array_equal(visited[:,-1],block_bits.sum())
    return visited


def evaluate(issued,anchor,target,transform):
    arrays = []
    for start in range(0,len(anchor),32):
        chunk = slice(start,start+32)
        prediction,variance = estimates(issued[chunk],anchor[chunk],target[chunk],transform)
        full = ((target[chunk,:,None]-issued[chunk])**2).mean(axis=1)
        exact_gaps = full[:,PAIR_LIST[:,1]]-full[:,PAIR_LIST[:,0]]
        full_read = prediction[:,FULL,PAIR_LIST[:,1]]-prediction[:,FULL,PAIR_LIST[:,0]]
        np.testing.assert_allclose(full_read,exact_gaps,atol=5e-12,rtol=1e-10)
        labels,margin,regret,stop_score,band_score,winner_band,band_scores = confidence_and_error(
            prediction,variance,full)
        visited = path(labels,variance)
        arrays.append((np.take_along_axis(margin,visited,axis=1),
                       np.take_along_axis(regret,visited,axis=1),stop_score,band_score,
                       winner_band,np.take_along_axis(band_scores,visited[:,:-1],axis=1).max(axis=1)))
    return tuple(np.concatenate([result[i] for result in arrays],axis=0) for i in range(len(arrays[0])))


def source_row(metadata,data):
    if data is None:
        return metadata,None
    margin,regret,decision,band,winner_band,path_band = data
    mask = regret[:,:-1]>ERR_TOL
    fixed = int(np.max(np.where(mask,np.arange(1,len(BLOCKS)+1),0)))
    return dict(**metadata, decision_rank=float(decision.max()),band_rank=float(band.max()),
                fixed_rank=fixed,winner_bands_rank=float(winner_band.max()),
                path_bands_rank=float(path_band.max())), data


def weather_case(key,raw,fit,old,transform,split,evaluator):
    region,station,year = key
    label = f"{station}-{year}"
    row = dict(unit=label,region=region,source=label,board=0,split=split,
               sha256=sha256(raw.read_bytes()).hexdigest(),windows=0,exclusion="")
    with gzip.open(raw,"rt",encoding="ascii") as stream:
        if not set(COLUMNS).issubset(stream.readline().split()):
            return {**row,"exclusion":"missing meteorological column"},None
    record = read_weather(raw,*key)
    if not len(record.features):
        return {**row,"exclusion":"no complete window"},None
    issued,anchor = forecasts(record,fit,old)
    return {**row,"windows":len(anchor)},evaluator(issued,anchor,record.future[:,:18],transform)



def weather_record(job):
    return source_row(*weather_case(*job,evaluate))

def weather(config):
    fit,old = [json.loads(p.read_text()) for p in (FIT,OLD)]
    transform = system(np.asarray(old["moments"]["covariance"])[:18,:18])
    keys = [(key,split) for split,items in config["weather"].items() for key in items]
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        files = list(pool.map(fetch,[key for key,_ in keys]))
    jobs = [(key,raw,fit,old,transform,split) for (key,split),raw in zip(keys,files,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(weather_record,jobs))


def physical_case(board,group,member,full,reduced,ids,transform,split,evaluator):
    with ZipFile(ARCHIVE) as archive:
        raw,_ = series(archive,member)
    row = dict(unit=group,region=group,source=Path(member).name,board=board,split=split,
               sha256=full["archive_sha256"],windows=len(raw),exclusion="")
    if not len(raw):
        return {**row,"exclusion":"no complete window"},None
    _,issued,anchor,target = prepare(raw,full,reduced,ids)
    return row,evaluator(issued,anchor,target,transform)



def physical_run(job):
    return source_row(*physical_case(*job,evaluate))

def physical(config):
    ancestor = json.loads(GAS_LOCK.read_text())
    full,reduced = [json.loads(p.read_text()) for p in (GAS_FIT,REDUCED)]
    assert digest(ARCHIVE)==full["archive_sha256"]
    ids = config["gas_coordinates"]
    transform = system(np.asarray(full["moments"]["covariance"])[np.ix_(ids,ids)])
    split_by = {g:s for s,groups in config["physical"].items() for g in groups}
    with ZipFile(ARCHIVE) as archive:
        manifest = members(archive)
    jobs = [(board,group,member,full,reduced,ids,transform,split_by[group])
            for (board,group,_),member in sorted(manifest.items()) if board in ancestor["test_boards"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(physical_run,jobs))


def split_rank(values,alpha):
    rank = math.ceil((len(values)+1)*(1.-alpha))
    return float(np.sort(values)[rank-1]) if rank<=len(values) else np.inf


def calibration(rows,alpha):
    cal = [row for row in rows if row["split"]=="calibration" and int(row["windows"])]
    units = sorted({row["unit"] for row in cal})
    quantiles = {}
    details = {}
    for method in (*METHODS[:3],*SECONDARY):
        details[method] = {unit:max(float(row[f"{'band' if method=='bands' else method}_rank"])
                                    for row in cal if row["unit"]==unit) for unit in units}
        quantiles[method] = split_rank(list(details[method].values()),alpha)
    assert quantiles["decision"]<=quantiles["bands"]
    return quantiles,details


def end_statistics(data,thresholds):
    confidence,regret,*_ = data
    n = len(regret)
    full = len(BLOCKS)
    output = {}
    for method in (*METHODS,*SECONDARY):
        if method in ("decision","bands",*SECONDARY):
            passes = confidence.copy()>thresholds[method]
            passes[:,full] = True
            step = passes.argmax(axis=1)
        else:
            fixed = thresholds.get(method,np.inf)
            step = np.full(n,int(min(fixed,full)))
        losses = regret[np.arange(n),step]
        wrong = (losses>ERR_TOL)&(step<full)
        output.update({f"{method}_reads":float(2.*step.mean()),
                       f"{method}_early":float(np.mean(step<full)),
                       f"{method}_wrong":float(wrong.mean()),
                       f"{method}_any_wrong":int(wrong.any()),
                       f"{method}_wrong_windows":int(wrong.sum()),
                       f"{method}_regret":float(losses.mean())})
    assert output["decision_reads"]<=output["bands_reads"]+1e-12
    return output


def summarize(rows,domain,config):
    thresholds,cal_scores = calibration(rows,config["alpha"])
    test = [r for r in rows if r["split"]=="test" and int(r["windows"])]
    groups = sorted({r["unit"] for r in test})
    files = [[r for r in test if r["unit"]==g] for g in groups]

    def board_mean(unit,field):
        board_ids = {int(r["board"]) for r in unit}
        return np.mean([np.mean([float(r[field]) for r in unit if int(r["board"])==board])
                        for board in sorted(board_ids)])

    keys = [f"{name}_{col}" for name in METHODS for col in ("reads","early","wrong","regret")]
    means = np.array([[board_mean(unit,field) for field in keys] for unit in files])
    rng = np.random.default_rng(config["bootstrap_seed"])
    samples = rng.integers(len(groups),size=(50_000,len(groups)))
    resampled = means[samples].mean(axis=1)
    pooled = dict(zip(keys,means.mean(axis=0).tolist()))
    contrasts = {}
    for name in ("bands","fixed"):
        base = resampled[:,keys.index(name+"_reads")]
        targeted = resampled[:,0]
        ok = base>0.
        contrasts[name] = dict(ratio=pooled["decision_reads"]/pooled[name+"_reads"] if pooled[name+"_reads"] else None,
                               interval=np.quantile(targeted[ok]/base[ok],[.025,.975]).tolist() if ok.any() else None)
    unit_wrong = {name:sum(any(int(r[name+"_any_wrong"]) for r in unit) for unit in files) for name in METHODS}
    extra = {}
    decision_by_unit = means[:,0]
    for name in SECONDARY:
        comparison = np.array([board_mean(unit,name+"_reads") for unit in files])
        draws_comparison = comparison[samples].mean(axis=1)
        usable = draws_comparison>0.
        interval = np.quantile(resampled[usable,0]/draws_comparison[usable],[.025,.975]).tolist() if usable.any() else None
        extra[name] = dict(mean_reads=float(comparison.mean()),
                           decision_to_baseline=float(decision_by_unit.mean()/comparison.mean()) if comparison.mean() else None,
                           interval=interval,
                           wrong_stop_units=sum(any(int(r[name+"_any_wrong"]) for r in unit) for unit in files))
    unweighted = {name:sum(int(row[name+"_wrong_windows"]) for row in test) for name in (*METHODS,*SECONDARY)}
    observed_wrong = unit_wrong["decision"]/len(groups)
    registry = dict(bands=.90,fixed=.95)
    count = len(cal_scores["decision"])
    passed = min(count,len(groups))>=12 and observed_wrong<=config["alpha"] and all(
        contrasts[name]["ratio"] is not None and contrasts[name]["interval"] is not None
        and contrasts[name]["ratio"]<=fraction and contrasts[name]["interval"][-1]<1.
        for name,fraction in registry.items()
    )
    result = dict(domain=domain,alpha=config["alpha"],calibration_units=count,
                  test_units=len(groups),test_windows=sum(int(r["windows"]) for r in test),
                  thresholds={k:(v if np.isfinite(v) else None) for k,v in thresholds.items()},
                  score_rank=math.ceil((count+1)*(1.-config["alpha"])),pooled=pooled,
                  wrong_early_stop_units=unit_wrong,wrong_early_stop_windows=unweighted,read_ratios=contrasts,
                  posthoc_baselines=extra,
                  primary_criterion_met=passed,calibration_unit_scores=cal_scores,
                  excluded={r["source"]:r["exclusion"] for r in rows if not int(r["windows"])})
    write(OUT/f"native_stop_{domain}.json",result)


def write(path,data):
    content = json.dumps(data,indent=2,allow_nan=False)+"\n"
    path.write_text(content)
    print(content,end="",flush=True)


def controls():
    rng = np.random.default_rng(19623)
    n = 16
    a = rng.normal(size=(18,18))
    transform = system(a@a.T+np.eye(18))
    issued = rng.normal(size=(n,18,3))
    anchor = rng.normal(size=(n,18))
    target = rng.normal(size=(n,18))
    a_pred,variance = estimates(issued,anchor,target,transform)
    full = ((target[...,None]-issued)**2).mean(axis=1)
    labels,_,_,decision,bands,_,_ = confidence_and_error(a_pred,variance,full)
    visited = path(labels,variance)
    checks = 0
    for stage in (1,3,6):
        at = visited[:,stage]
        keep = np.zeros_like(target,dtype=bool)
        for i,mask in enumerate(at):
            keep[i,BLOCKS[(mask&BLOCK_BITS)!=0]] = True
        bumped = np.where(keep,target,rng.normal(size=target.shape))
        pred,_ = estimates(issued,anchor,bumped,transform)
        observed_paths = path(pred.argmin(axis=2),variance)
        np.testing.assert_array_equal(observed_paths[:,:stage+2],visited[:,:stage+2])
        np.testing.assert_array_equal(a_pred[np.arange(n),at],pred[np.arange(n),at])
        checks += n
    scores = np.array([0.,1.,1.,2.,3.,4.,8.])
    errors,attempts = 0,0
    for cal in combinations(range(len(scores)),3):
        q = split_rank(scores[list(cal)],.3)
        for test in sorted(set(range(len(scores)))-set(cal)):
            errors += int(scores[test]>q)
            attempts += 1
    assert errors/attempts<=.3
    write(OUT/"native_stop_controls.json", dict(subset_counts=len(MASKS),masked_path_checks=checks,
          conformal_rank_draws=attempts,conformal_misses=errors,
          strictly_smaller_confidence_scores=int(np.count_nonzero(decision<bands))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("controls","weather","physical","stats"))
    mode = parser.parse_args().mode
    config = json.loads(CONFIG.read_text())
    if mode=="controls":
        controls()
        return
    if mode=="stats":
        for domain in ("weather","physical"):
            with (OUT/f"native_stop_{domain}_files.csv").open() as stream:
                summarize(list(csv.DictReader(stream)),domain,config)
        return
    for name,expected in config["parent_locks"].items():
        assert sha256((Path("configs/icml")/name).read_bytes()).hexdigest()==expected,name
    outputs = (weather if mode=="weather" else physical)(config)
    thresholds,_ = calibration([r for r,_ in outputs],config["alpha"])
    rows = [{**r,**end_statistics(data,thresholds)} if data is not None else r for r,data in outputs]
    with (OUT/f"native_stop_{mode}_files.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,mode,config)


if __name__=="__main__":
    main()
