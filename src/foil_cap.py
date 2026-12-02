"""Calibrate a bound on forecast displacement and test it on measured PIV."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_update_cap import quadratic, weights
from selection_data import CONFIG, ROOT, clip_path, prepare_one, record_id
from selection_forecasts import Operator, phases
from wake_fetch import install_asset

RESULTS = Path("results/icml")
WINDOWS = CONFIG/"foil_cap_windows.json"
ASSETS = CONFIG/"foil_cap_assets.json"
LOCK = RESULTS/"foil_cap_lock.json"
MODELS = ("unet-finetune","deeponet-finetune")
METHODS = ("no_read","full","constant","forecast_cap","input_cap")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fetch(stage):
    records = [r for r in read(WINDOWS) if r["phase"]==stage]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(prepare_one,records))
        list(pool.map(install_model,read(ASSETS)))


def install_model(row):
    install_asset(row,ROOT)


def score_worker(task):
    name,records,threads = task
    import torch
    torch.set_num_threads(threads)
    forecaster = Operator("foil",name,(20,64,128))
    output = []
    for record in records:
        start,sim = record["start"],record["sim"]
        reynolds,_ = record_id(sim)
        uv = np.load(clip_path("foil",sim,start),mmap_mode="r")[:,::2,::2]
        rows,cols = np.indices(uv.shape[1:3])
        phase,_ = phases(record)
        nominal = ((rows%4)*4+cols%4==phase) & (rows<60)
        iy,ix = np.where(nominal)
        physically_read = nominal.copy()
        physically_read[iy+4,ix] = True
        target = ~physically_read
        history = np.zeros((20,64,128,3),dtype=np.float32)
        history[...,:2] = uv[:20]
        initial = forecaster(history,None)
        context = np.concatenate((history[10:],initial[:10]))
        no_read = forecaster(context,None)[:10,...,:2][:,target].astype(float)
        forecasts = []
        for shift in (0,4):
            restarted = context.copy()
            delta = uv[20:30,iy+shift,ix].astype(float)-context[10:,iy,ix,:2]
            restarted[10:,iy,ix,:2] = uv[20:30,iy+shift,ix]
            after = forecaster(restarted,None)[:10,...,:2][:,target].astype(float)
            forecasts.append((shift,after-no_read,float(np.sqrt(np.mean(delta**2)))))
        # Future truth is used only when scoring issued forecasts.
        truth = uv[30:40][:,target].astype(float)
        error = truth-no_read
        base = float(np.mean(error**2))
        for shift,change,read_norm in forecasts:
            squared = float(np.mean(change**2))
            linear = float(2*np.mean(error*change))
            result = dict(model=name,re=reynolds,sim=sim,start=start,shift=shift,
                          read_sites=len(iy),target_sites=int(target.sum()),base=base,
                          squared=squared,linear=linear,input_norm=read_norm)
            assert all(np.isfinite(v) for v in (base,squared,linear,read_norm))
            output.append(result)
    return output


def scores(stage,workers,threads):
    if stage=="test":
        locked = read(LOCK)
        assert locked["authority"]==authority()
    records = [r for r in read(WINDOWS) if r["phase"]==stage]
    # U-Net dominates CPU time. Reserve one in eight workers for DeepONet.
    deep_workers = max(1,workers//8)
    num_chunks = dict(zip(MODELS,(max(1,workers-deep_workers),deep_workers)))
    jobs = [(name,list(chunk),threads) for name in MODELS
            for chunk in np.array_split(np.array(records,dtype=object),num_chunks[name])
            if len(chunk)]
    with ProcessPoolExecutor(workers) as pool:
        outcomes = [r for cohort in pool.map(score_worker,jobs) for r in cohort]
    frame = pd.DataFrame(outcomes).sort_values(["model","re","sim","start","shift"])
    assert len(frame)==2*len(MODELS)*len(records)
    frame.to_csv(RESULTS/f"foil_cap_{stage}_terms.csv",index=False)
    print(stage,len(frame),flush=True)


def authority():
    return {name:digest(path) for name,path in dict(
        windows=WINDOWS,assets=ASSETS,protocol=CONFIG/"foil_cap.md",
        calibration=RESULTS/"foil_cap_cal_terms.csv").items()}


def balanced(frame):
    recordings = frame.groupby("re")["sim"].transform("nunique")
    samples = frame.groupby("sim")["start"].transform("size")
    weight = 1/(recordings*samples)
    return (weight/weight.sum()).to_numpy()


def norm_for(name,frame):
    return np.sqrt(frame["squared"].to_numpy()) if name=="forecast_cap" else frame["input_norm"].to_numpy()


def fit():
    terms = pd.read_csv(RESULTS/"foil_cap_cal_terms.csv",float_precision="round_trip")
    parameters = {}
    for name,table in terms.groupby("model"):
        weight = balanced(table)
        base,lin,sq = (table[k].to_numpy() for k in ("base","linear","squared"))
        scalar = float(np.clip((weight@lin)/(2*(weight@sq)),0,1))
        fitted = dict(constant=scalar)
        search = np.r_[np.arange(.1,1.,.1),.95,.975,1.]
        for rule in ("forecast_cap","input_cap"):
            value = norm_for(rule,table)
            grid = np.r_[0,np.quantile(value,search),np.inf]
            calibration_loss = [weight@quadratic(base,lin,sq,weights(c,value)) for c in grid]
            best = grid[np.argmin(calibration_loss)]
            fitted[rule] = float(best) if np.isfinite(best) else None
        parameters[name] = fitted
    record = dict(authority=authority(),models=parameters)
    if LOCK.exists() and read(LOCK)!=record:
        raise ValueError("Existing calibration lock differs from the deterministic fit")
    LOCK.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(parameters,flush=True)


def predictions(frame,parameters):
    out = frame.copy()
    base,lin,sq = (out[k].to_numpy() for k in ("base","linear","squared"))
    out["no_read"] = base
    out["full"] = quadratic(base,lin,sq,1.)
    out["constant"] = quadratic(base,lin,sq,parameters["constant"])
    for rule in ("forecast_cap","input_cap"):
        cap = parameters[rule]
        w = weights(np.inf if cap is None else cap,norm_for(rule,out))
        out[rule] = quadratic(base,lin,sq,w)
        out["weight_"+rule] = w
    return out


def summarize():
    lock = read(LOCK)
    assert lock["authority"]==authority()
    data = pd.read_csv(RESULTS/"foil_cap_test_terms.csv",float_precision="round_trip")
    output = {}
    frames = []
    for index,model in enumerate(MODELS):
        frame = predictions(data[data["model"]==model],lock["models"][model])
        frames.append(frame)
        model_results = {}
        rng = np.random.default_rng(560201+index)
        resamples = None
        for shift,arm in frame.groupby("shift"):
            table = arm.groupby(["re","sim"])[list(METHODS)].mean().groupby("re").mean()
            mean = table.mean()
            if resamples is None:
                resamples = rng.integers(len(table),size=(30000,len(table)))
            values = table.to_numpy()[resamples].mean(1)
            paired = {}
            for k in METHODS[:-2]+("input_cap",):
                ref = METHODS.index(k)
                chance = 1-values[:,METHODS.index("forecast_cap")]/values[:,ref]
                paired[k] = dict(reduction=float(1-mean["forecast_cap"]/mean[k]),
                                 interval=np.quantile(chance,[.0125,.9875]).tolist())
            model_results[str(shift)] = dict(reynolds_groups=len(table),
                                            velocity_vector_reads=int(10*arm["read_sites"].sum()),
                                            mean_mse=mean.to_dict(),contrasts=paired)
        s,a = (model_results[k]["contrasts"] for k in ("4","0"))
        model_results["passes"] = bool(s["full"]["reduction"]>=.02 and s["constant"]["reduction"]>=.01
                                      and min(s["full"]["interval"][0],s["constant"]["interval"][0])>0
                                      and a["full"]["interval"][0]>-.01)
        output[model] = model_results
    pd.concat(frames).to_csv(RESULTS/"foil_cap_predictions.csv",index=False)
    (RESULTS/"foil_cap.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps(output,indent=2),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("fetch","score","fit","summary"))
    p.add_argument("--stage",choices=("cal","test"),default="cal")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--threads",type=int,default=3)
    args = p.parse_args()
    if args.action=="fetch":
        fetch(args.stage)
    elif args.action=="score":
        scores(args.stage,args.workers,args.threads)
    elif args.action=="fit":
        fit()
    else:
        summarize()
