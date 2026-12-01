"""Exact finite-noise replay on the frozen physical sensor-array forecasts."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from joint_decode import MASKS, inverse_probability_weights, native_probabilities
from joint_decode_experiment import forecast
from native_colored_source import DATA, SOURCE_LOCK
from native_minimax import noise_neutral_coupling
from spectral_guard import error_matrix
from twin_native_noise import ARCHIVE, FIT, digest, example, members, series


OUT = Path("results/icml")
TABLE = OUT/"native_colored_runs.csv.gz"
SUMMARY = OUT/"native_colored.json"
NOISE = OUT/"native_colored_diagnostics.json"
LEVELS = (0., .5, 1., 2.)
TIMES = np.array([100,200,300,600,700,800])*10**6
SECOND = 10**9


def differences(path, start):
    with np.load(path) as data:
        time = data["ts"]
        vector = data["xyz"]
    time = time-time[0]
    order = np.argsort(time, kind="stable")
    time = time[order]
    keep = np.r_[time[:-1]!=time[1:], True]
    time, vector = time[keep], vector[order[keep]]
    if time[-1] < (start+599.8)*SECOND:
        raise ValueError(f"The source does not cover the locked complete window: {path}")
    targets = np.arange(start,start+600)[:,None]*SECOND+TIMES
    end = np.searchsorted(time,targets,side="right")-1
    delay = targets-time[end]
    steps = time[end]-time[end-1]
    enough = np.all((end>0)&(delay>=0)&(delay<=20_000_000)&
                    (steps>=1_000_000)&(steps<=20_000_000),axis=1)
    enough &= np.all(np.diff(end,axis=1)>1,axis=1)
    good, end = targets[enough], end[enough]
    # Independent Python timestamp search on the first, middle, and last eligible seconds.
    clock = time.tolist()
    for i in (0,len(end)//2,len(end)-1):
        candidate = [bisect_right(clock,int(t))-1 for t in good[i]]
        np.testing.assert_array_equal(end[i],candidate)
    return (vector[end]-vector[end-1])/np.sqrt(2)


def noise_sources(scale):
    device_data, diagnostics = {}, {}
    for s in json.loads(SOURCE_LOCK.read_text()):
        for topic in s["topics"]:
            key = f"{s['device']}-{topic}"
            path = DATA/f"{key}.npz"
            pilot, hold = differences(path,120),differences(path,1440)
            rms = np.sqrt((pilot**2).mean(axis=(0,1)))
            calibration = (pilot/rms*scale).reshape(-1,18)
            replay = (hold/rms*scale).reshape(-1,18)
            a = calibration.T@calibration/len(calibration)
            b = replay.T@replay/len(replay)
            denominator = np.sqrt(np.linalg.norm(b[:9,:9],2)*np.linalg.norm(b[9:,9:],2))
            diagnostics[key] = {"pilot_blocks":len(pilot), "test_blocks":len(hold), "pilot_axis_rms":rms.tolist(),
                                "pilot_cross_norm":float(np.linalg.norm(a[:9,9:],2)),
                                "test_cross_norm":float(np.linalg.norm(b[:9,9:],2)),
                                "test_normalized_cross_norm":float(np.linalg.norm(b[:9,9:],2)/denominator),
                                "pilot_to_test_cross_distance":float(np.linalg.norm((b-a)[:9,9:],2))}
            device_data[key] = (a,b,replay)
    return device_data,diagnostics


def laws(contrast,independent,covariance):
    return np.stack([noise_neutral_coupling(d,p,covariance) for d,p in zip(contrast,independent)])


def average_loss(contrast,p,weight,dense_weight,signal_error,disturbance=None,independent=None,limit=None):
    clean = (p*signal_error**2).sum(axis=1)
    if disturbance is None:
        return clean
    noise = np.einsum("nki,ij,nkj->nk",dense_weight,disturbance,dense_weight)
    if independent is not None:
        expanded = error_matrix(weight,contrast,p)
        alternate = np.linalg.eigvalsh(expanded@expanded.transpose(0,2,1))[:,-1]
        np.testing.assert_allclose(alternate,limit,atol=1e-12,rtol=5e-10)
        H = np.einsum("nk,nki,nkj->nij",p-independent,dense_weight[:,:,:9],dense_weight[:,:,9:])
        np.testing.assert_allclose(((p-independent)*noise).sum(axis=1),
                                   2*np.einsum("nij,ij->n",H,disturbance[:9,9:]),rtol=1e-9,atol=1e-12)
    return clean,(p*noise).sum(axis=1)


def replay_run(source,lock,devices,direct):
    prediction = forecast(source,lock["model"])[:,:18]
    C = np.array(lock["moments"]["covariance"])[:18,:18]
    d = (prediction-source.persistence[:,:18])/9.
    actual = source.future[:,:18]-prediction-lock["moments"]["center"][:18]
    independent = native_probabilities(d,C)
    coupled = laws(d,independent,C)
    weight = inverse_probability_weights(d,independent)
    dense = np.zeros((len(d),9,18))
    for i,read in enumerate(MASKS):
        dense[:,i,read] = weight[:,i]
    clean = (dense@actual[:,:,None])[:,:,0]-(d*actual).sum(axis=1)[:,None]
    baseline = error_matrix(weight,d,independent)
    cap = np.linalg.eigvalsh(baseline@baseline.transpose(0,2,1))[:,-1]
    table = []
    for key,(pilot,covariance,noise) in devices.items():
        a0,a1 = average_loss(d,independent,weight,dense,clean,covariance)
        b0,b1 = average_loss(d,coupled,weight,dense,clean,covariance,independent,cap)
        informed = laws(d,independent,C+pilot)
        c0,c1 = average_loss(d,informed,weight,dense,clean,covariance,independent,cap)
        if direct:
            for distribution,reference in ((independent,a0+a1),(coupled,b0+b1),(informed,c0+c1)):
                for n in range(min(2,len(d))):
                    errors = noise@dense[n].T
                    actual = ((clean[n]+errors)**2+(clean[n]-errors)**2)/2
                    finite = (actual@distribution[n]).mean()
                    np.testing.assert_allclose(finite,reference[n],atol=2e-13,rtol=2e-13)
        for level in LEVELS:
            table.append({"noise_source":key,"strength":level,
                          "independent":float(np.mean(a0+level**2*a1)),
                          "coupling":float(np.mean(b0+level**2*b1)),
                          "noise_informed":float(np.mean(c0+c1)) if level==1. else np.nan,
                          "change_in_noise_mse_at_unit_strength":float(np.mean(b1-a1))})
    return table


def summarize(frame):
    output = {"replayed_noise_design":"sign-symmetrized stationary gyro increments",
              "signal_windows":int(frame[["board","condition","repeat","windows"]].drop_duplicates().windows.sum()),
              "noise":json.loads(NOISE.read_text()),"results_by_strength":{}}
    rng = np.random.default_rng(301402)
    for strength, group in frame.groupby("strength",sort=True):
        details = {}
        for device,data in group.groupby("noise_source",sort=True):
            key = ["independent","coupling","noise_informed","change_in_noise_mse_at_unit_strength"]
            scores = data.groupby(["board","condition"])[key].mean().groupby("condition").mean()
            assert len(scores)==40
            means = scores.mean()
            draw = rng.integers(0,len(scores),size=(50_000,len(scores)))
            loss = scores[["independent","coupling"]].to_numpy()[draw].mean(axis=1)
            info = {"independent_rmse":float(np.sqrt(means.independent)),
                    "coupled_rmse":float(np.sqrt(means.coupling)),
                    "coupled_to_independent_rmse":float(np.sqrt(means.coupling/means.independent)),
                    "coupled_rmse_ratio_condition_interval":np.quantile(np.sqrt(loss[:,1]/loss[:,0]),[.025,.975]).tolist(),
                    "change_in_noise_mse_at_unit_strength":float(means.change_in_noise_mse_at_unit_strength)}
            if strength==1.:
                info["noise_informed_rmse"] = float(np.sqrt(means.noise_informed))
            details[device] = info
        output["results_by_strength"][str(strength)] = {
            "equal_source_median_rmse_ratio":float(np.median([r["coupled_to_independent_rmse"] for r in details.values()])),
            "noise_sources":details}
    payload = json.dumps(output,indent=2,allow_nan=False)+"\n"
    SUMMARY.write_text(payload)
    print({s:info["equal_source_median_rmse_ratio"] for s,info in output["results_by_strength"].items()})


def evaluate():
    lock = json.loads(FIT.read_text())
    if digest(ARCHIVE) != lock["archive_sha256"]:
        raise ValueError("The signal archive no longer agrees with the preregistered source")
    C = np.array(lock["moments"]["covariance"])[:18,:18]
    devices,diagnostics = noise_sources(np.sqrt(np.trace(C)/18.))
    NOISE.write_text(json.dumps(diagnostics,indent=2)+"\n")
    output, boards = [],set()
    with ZipFile(ARCHIVE) as archive:
        index = members(archive)
        for (board,condition,repeat), path in sorted(index.items()):
            if board<3:
                continue
            raw,_ = series(archive,path)
            if not len(raw):
                raise ValueError(f"An established signal episode failed the locked clock rule: {path}")
            record = example((raw-lock["mean"])/lock["std"])
            variations = replay_run(record,lock,devices,board not in boards)
            output.extend({"board":board,"condition":condition,"repeat":repeat,"windows":len(raw),**row}
                          for row in variations)
            boards.add(board)
    frame = pd.DataFrame(output)
    frame.to_csv(TABLE,index=False,compression={"method":"gzip","mtime":0})
    summarize(frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("test","stats"))
    if parser.parse_args().stage=="test":
        evaluate()
    else:
        summarize(pd.read_csv(TABLE,float_precision="round_trip"))
