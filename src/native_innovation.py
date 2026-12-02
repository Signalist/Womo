"""Terminal verification using observed Mahalanobis energy and a Student tail."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import gammaln, stdtr

from native_gain import features, prediction, train_gain
from native_regret import quantiles
from native_stop import ERR_TOL, PAIR_ID, estimates, split_rank, system
from native_terminal import first_unsafe_priority, summarize_window_choices
from native_value import positive_normal_gain, scores, traces
from native_wisdm import fit, forecasts


CONFIG = Path("configs/icml/native_innovation.json")
CACHE = Path("cache/icml/native_innovation")
RESULT = Path("results/icml/native_innovation.json")
PRIMARY = "student"
CONTROLS = ("gaussian", "learned", "gaussian_scaled")


def source(cfg):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE/"gait.zip"
    if not path.exists():
        tmp = path.with_suffix(".zip.part")
        subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--connect-timeout", "25",
                        "--max-time", "240", "--silent", "--show-error", "--output", str(tmp),
                        cfg["archive_url"]], check=True)
        with tmp.open("rb") as inp:
            assert file_digest(inp, "sha256").hexdigest() == cfg["archive_sha256"]
        tmp.replace(path)
    assert path.stat().st_size == cfg["archive_bytes"]
    with path.open("rb") as inp:
        assert file_digest(inp, "sha256").hexdigest() == cfg["archive_sha256"]
    return path


def participant(archive, members, cfg):
    block = cfg["window_frames"]
    windows = []
    input_rows = invalid_rows = 0
    for member in members:
        with archive.open(member) as inp:
            frame = pd.read_csv(inp, usecols=cfg["acceleration_columns"])
        x = frame[cfg["acceleration_columns"]].apply(pd.to_numeric,errors="coerce").to_numpy(dtype=float)
        x /= cfg["gravity"]
        valid = np.isfinite(x).all(axis=1)
        input_rows += len(x)
        invalid_rows += int((~valid).sum())
        limits = np.r_[0, np.flatnonzero(valid[1:]!=valid[:-1])+1, len(x)]
        for start, end in zip(limits,limits[1:]):
            if end-start<block or not valid[start]:
                continue
            keep = (end-start)//block*block
            windows.append(x[start:start+keep].reshape(-1,block,3))
    result = np.concatenate(windows) if windows else np.empty((0,block,3))
    return result,dict(trials=len(members),input_rows=input_rows,invalid_rows=invalid_rows,
                       retained_rows=len(result)*block,windows=len(result))


def positive_student_gain(gap, scale, df):
    """Expected positive part of scale*Student(df) minus nonnegative gap."""
    a = np.divide(gap,scale,out=np.zeros_like(gap),where=scale>0.)
    exponent = gammaln((df+1)/2.)-gammaln(df/2.)-.5*np.log(df*np.pi)
    log_density = exponent-.5*(df+1)*np.log1p(a**2/df)
    truncated_mean = np.exp(log_density+np.log(df+a**2))/(df-1)
    advantage = scale*truncated_mean-gap*stdtr(df,-a)
    return np.maximum(advantage,0.)


def innovation_scores(data, cfg, model, floor_decoder, prefix_cholesky):
    prior = cfg["degrees_of_freedom"]
    floor = cfg["floor_frames"]
    observed_size = 3*floor
    df = prior+observed_size
    prefix = cfg["prefix_frames"]
    available = np.zeros_like(data)
    available[:,:prefix+floor] = data[:,:prefix+floor]
    issued,target = forecasts(available,prefix,model["ridge"])
    anchor = issued[..., -1]+model["residual_mean"]
    observed = (target-anchor)[:,:observed_size]
    standardized = solve_triangular(prefix_cholesky,observed.T,lower=True)
    energy = (standardized**2).sum(axis=0)
    predicted,variance = estimates(issued,anchor,target,floor_decoder)
    predicted = predicted[:,1]
    variance = variance[:,1]
    winner = predicted.argmin(axis=1)
    gap = predicted-predicted[np.arange(len(predicted)),winner,None]
    var = np.take_along_axis(variance,PAIR_ID[winner],axis=1)
    # The fitted matrix is a covariance, hence prior-2 rather than prior.
    parameter = np.maximum(var*(prior-2+energy[:,None])/df,0.)
    values = {
        "student": positive_student_gain(gap,np.sqrt(parameter),df),
        "gaussian_scaled": positive_normal_gain(gap,parameter*df/(df-2.)),
        "gaussian": positive_normal_gain(gap,var),
    }
    for gains in values.values():
        gains[np.arange(len(gains)),winner] = 0.
    return {name: pair.max(axis=1) for name,pair in values.items()}


def priorities(data, known, model, decoder, chol, learner, cfg):
    primary = innovation_scores(data,cfg,model,decoder,chol)
    floor = cfg["floor_frames"]
    np.testing.assert_allclose(primary["gaussian"],known["current_risk"][:,floor],atol=3e-13,rtol=1e-7)
    x = features(data,known,cfg["prefix_frames"])[:,floor:floor+1]
    primary["learned"] = prediction(x,learner)[:,0]
    return primary


def compare_regrets(candidate, rival, boot, relative=True):
    diff = candidate-rival
    out = {"candidate_minus_rival_interval": quantiles(diff[boot].mean(axis=1))}
    if relative:
        denominator = rival[boot].mean(axis=1)
        out["reduction"] = float(1.-candidate.mean()/rival.mean()) if rival.mean() else None
        out["reduction_interval"] = (quantiles(1.-candidate[boot].mean(axis=1)/denominator)
                                     if np.all(denominator>0.) else None)
    return out


def summarize(cfg, groups, data, cuts, reference, primary=PRIMARY, controls=CONTROLS):
    calibrated = (primary, *controls, "fixed_count")
    methods = (*calibrated, "full", "no_read")
    test = [p for p in groups["test"] if "outcomes" in data[p]]
    counts = {name:sum(data[p]["windows"] for p in group) for name,group in groups.items()}
    full = cfg["window_frames"]-cfg["prefix_frames"]
    test_full = full*counts["test"]
    calibration = full*counts["calibration"]
    all_full = full*sum(counts.values())
    pilot = all_full-test_full
    oracle = float(np.mean([data[p]["oracle_mse"] for p in test]))
    benefit = float(np.mean([data[p]["reference_improvement"] for p in test]))
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    boot = rng.integers(len(test),size=(cfg["bootstrap_repetitions"],len(test)))
    out, test_reads = {}, {}
    for name in methods:
        rows = [data[p]["outcomes"][name] for p in test]
        per_person = np.array([a["frames"]/data[p]["windows"] for p,a in zip(test,rows)])
        test_reads[name] = per_person
        requests = sum(r["frames"] for r in rows)
        regret = float(np.mean([r["mean_regret"] for r in rows]))
        saved = test_full-requests
        out[name] = dict(
            mean_reads=float(np.mean(per_person)), requests=requests, mean_regret=regret, mean_mse=oracle+regret,
            over_budget_units=sum(r["over_budget"] for r in rows), completions=sum(r["completed_windows"] for r in rows),
            retained_improvement=1.-regret/benefit if benefit else None,
            all_in_saving=saved/all_full if name!="no_read" else 1.,
            calibration_co_service_saving=saved/(test_full+calibration) if name!="no_read" else 1.,
            extra_pilot_saving=(saved-(pilot if name in calibrated else 0))/test_full)
    main = out[primary]
    losses = {name: np.array([data[p]["same_count"][name] for p in test])
              for name in (primary,*controls,"oracle")}
    matched = {}
    for name in (*controls,"oracle"):
        rival = losses[name]
        matched[name] = dict(
            mean_regret=float(rival.mean()), over_budget_units=int(sum(r>data[p]["budget"] for r,p in zip(rival,test))),
            **compare_regrets(losses[primary],rival,boot,relative=name!="oracle"))
    scaled = {}
    if primary != "gaussian_scaled":
        scaled["equal_cost_scaled_gaussian"] = {
            name: compare_regrets(losses["gaussian_scaled"],losses[name],boot) for name in ("gaussian","learned")
        }
    candidate_reads,fixed_reads=test_reads[primary],test_reads["fixed_count"]
    fixed_den = fixed_reads[boot].mean(axis=1)
    fixed_ratios = np.divide(candidate_reads[boot].mean(axis=1),fixed_den,
                             out=np.ones_like(fixed_den),where=fixed_den>0.)
    fixed = dict(saving=float(1.-candidate_reads.mean()/fixed_reads.mean()) if fixed_reads.mean() else 0.,
                 interval=quantiles(1.-fixed_ratios))
    required = [matched[k] for k in ("gaussian","learned")]
    gates=dict(
        eligible=len(test)>=cfg["minimum_test_people"],
        safety=main["over_budget_units"]/len(test)<=cfg["alpha"],
        all_in_saving=main["all_in_saving"]>=cfg["minimum_all_in_saving"],
        fixed_saving=fixed["saving"]>=cfg["minimum_fixed_saving"] and fixed["interval"][0]>0.,
        matched_regret=all(r["reduction"] is not None and r["reduction"]>=cfg["minimum_matched_regret_reduction"]
                           and r["reduction_interval"] is not None and r["reduction_interval"][0]>0. for r in required))
    return dict(
        source_sha256=cfg["archive_sha256"], split=groups, windows=counts, eligible_test_people=len(test),
        reference=reference, cutoff_rank=int(np.ceil((1+sum("scores" in data[p] for p in groups["calibration"]))*(1.-cfg["alpha"]))),
        cutoffs={k:v if np.isfinite(v) else str(v) for k,v in cuts.items()},
        outcomes=out, fixed_comparison=fixed, equal_cost=matched, **scaled, gates=gates,
        primary_passed=all(gates.values()), people=data)


def run_cases(cfg, subject_ids, read_participant, primary=PRIMARY, controls=CONTROLS):
    calibrated = (primary, *controls, "fixed_count")
    order = np.random.default_rng(cfg["split_seed"]).permutation(subject_ids).tolist()
    a = cfg["forecast_people"]
    b = a+cfg["priority_people"]
    c = b+cfg["calibration_people"]
    groups = dict(forecast=order[:a],priority=order[a:b],calibration=order[b:c],test=order[c:])
    people = {}
    fit_cases=[]
    for p in groups["forecast"]:
        x,people[p]=read_participant(p)
        if len(x):
            fit_cases.append(x)
    model=fit(fit_cases,cfg)
    full = cfg["window_frames"]-cfg["prefix_frames"]
    floor=cfg["floor_frames"]
    moment=model["moment"]
    observed=np.arange(3*floor)
    chol=np.linalg.cholesky(moment[np.ix_(observed,observed)])
    base_decoder=system(moment,[np.arange(3*k) for k in range(full+1)])
    floor_decoder=system(moment,[np.empty(0,dtype=int),observed,np.arange(3*full)])
    training_reference=[traces(x,cfg,model,base_decoder)[-1] for x in fit_cases]
    reference=min(("fixed","prefix"),key=lambda m: np.mean([y[m].mean() for y in training_reference]))
    train_x,train_y=[],[]
    for p in groups["priority"]:
        x,people[p]=read_participant(p)
        if len(x):
            regret,known,_,_=traces(x,cfg,model,base_decoder)
            train_x.append(features(x,known,cfg["prefix_frames"])[:,floor:floor+1])
            train_y.append(regret[:,floor:floor+1])
    learner=train_gain(train_x,train_y,cfg)
    cal={m:[] for m in calibrated}
    for p in groups["calibration"]:
        x,people[p]=read_participant(p)
        if len(x):
            regret,known,oracle,baselines=traces(x,cfg,model,base_decoder)
            budget=float(cfg["regret_fraction"]*(baselines[reference]-oracle).mean()+ERR_TOL)
            ranking=priorities(x,known,model,floor_decoder,chol,learner,cfg)
            values={m:-first_unsafe_priority(vec,regret[:,floor],budget) for m,vec in ranking.items()}
            values.update(scores(regret,{},{},budget))
            for m,v in values.items():
                cal[m].append(v)
            people[p].update(budget=budget,scores={m:v if np.isfinite(v) else str(v) for m,v in values.items()})
    cuts={m:split_rank(vals,cfg["alpha"]) for m,vals in cal.items()}
    print("Frozen terminal cutoffs",cuts,flush=True)
    for p in groups["test"]:
        x,people[p]=read_participant(p)
        if len(x):
            regret,known,oracle,baselines=traces(x,cfg,model,base_decoder)
            baseline=baselines[reference]-oracle
            budget=float(cfg["regret_fraction"]*baseline.mean()+ERR_TOL)
            ranking=priorities(x,known,model,floor_decoder,chol,learner,cfg)
            performance,same,_=summarize_window_choices(regret,baseline,ranking,budget,cuts,floor,primary=primary)
            people[p].update(budget=budget,oracle_mse=float(oracle.mean()),reference_improvement=float(baseline.mean()),
                             outcomes=performance,same_count=same)
    return summarize(cfg,groups,people,cuts,reference,primary,controls)


def run(cfg):
    with ZipFile(source(cfg)) as zip_file:
        folders = {}
        root = cfg["record_root"]
        for member in sorted(zip_file.namelist()):
            if member.startswith(root) and member.lower().endswith(".csv"):
                folder,_ = PurePosixPath(member[len(root):]).parts
                folders.setdefault(folder,[]).append(member)
        members = dict(enumerate((folders[key] for key in sorted(folders)),1))
        assert len(members)==cfg["available_people"] and all(len(records)==10 for records in members.values())
        result = run_cases(cfg, np.arange(1,len(members)+1),
                           lambda p: participant(zip_file,members[p],cfg))
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    report(result)


def report(result):
    for key in ("eligible_test_people","windows","cutoff_rank","cutoffs","outcomes",
                "fixed_comparison","equal_cost","equal_cost_scaled_gaussian","gates","primary_passed"):
        if key in result:
            print(key,result[key])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("run","stats"))
    if parser.parse_args().action=="run":
        run(json.loads(CONFIG.read_text()))
    else:
        report(json.loads(RESULT.read_text()))
