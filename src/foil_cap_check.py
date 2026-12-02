"""Recompute clip geometry, calibration risk, and Reynolds-level point estimates."""
import csv
from collections import defaultdict
from math import isclose, sqrt
from pathlib import Path
import json

import numpy as np

ROOT = Path("results/icml")
METHODS = ("no_read","full","constant","forecast_cap","input_cap")


def read_csv(name):
    with (ROOT/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def avg_re(rows,score):
    by_condition = defaultdict(lambda:defaultdict(list))
    for r in rows:
        by_condition[r["re"]][r["sim"]].append(score(r))
    return np.mean([np.mean([np.mean(values) for values in group.values()])
                    for group in by_condition.values()])


def proxy(row, name):
    return sqrt(float(row["squared"])) if name=="forecast_cap" else float(row["input_norm"])


def mse(row,w):
    base,linear,squared = (float(row[k]) for k in ("base","linear","squared"))
    return base+w*(w*squared-linear)


def expected_weight(q,cap):
    if cap==0:
        return 0.
    return min(1.,cap/q) if cap is not None and q>0 else 1.


def verify_cal(rows, parameters):
    mean_cross = avg_re(rows,lambda r:float(r["linear"]))
    mean_norm = avg_re(rows,lambda r:float(r["squared"]))
    optimum = min(1,max(0,mean_cross/(2*mean_norm)))
    assert isclose(optimum,parameters["constant"],rel_tol=1e-13,abs_tol=1e-13)
    for kind in ("forecast_cap","input_cap"):
        spectrum = [proxy(r,kind) for r in rows]
        allowed = [0,*np.quantile(spectrum,[.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.975,1]),None]
        fitted = parameters[kind]
        assert any(c==fitted or (c is not None and fitted is not None and
                                 isclose(c,fitted,rel_tol=1e-13)) for c in allowed)
        risks = [avg_re(rows,lambda r:mse(r,expected_weight(proxy(r,kind),cap)))
                 for cap in allowed]
        expected = avg_re(rows,lambda r:mse(r,expected_weight(proxy(r,kind),fitted)))
        assert isclose(expected,min(risks),rel_tol=1e-13)


def check():
    windows = json.loads(Path("configs/icml/foil_cap_windows.json").read_text())
    old_windows = json.loads(Path("configs/icml/foil_selection_windows.json").read_text())
    historical = defaultdict(list)
    for old in old_windows:
        historical[old["sim"]].append(old["start"])
    condition = defaultdict(set)
    recorded = defaultdict(list)
    for clip in windows:
        expected = historical[clip["sim"]]+[300,550,800,1050,1300,1590,1900,2060]
        assert all(abs(clip["start"]-other)>=40 for other in expected+recorded[clip["sim"]])
        assert isclose(clip["time_end"]-clip["time_start"],.195,abs_tol=1e-8)
        recorded[clip["sim"]].append(clip["start"])
        condition[clip["phase"]].add(clip["sim"].split("_")[0])
    assert not condition["cal"] & condition["test"]

    results = json.loads((ROOT/"foil_cap.json").read_text())
    lock = json.loads((ROOT/"foil_cap_lock.json").read_text())
    cal = read_csv("foil_cap_cal_terms.csv")
    rows = read_csv("foil_cap_predictions.csv")
    model_summary = {}
    for name,parameters in lock["models"].items():
        verify_cal([row for row in cal if row["model"]==name],parameters)
        by_shift = {}
        for shift in ("0","4"):
            chosen = [r for r in rows if r["model"]==name and r["shift"]==shift]
            assert {(r["sim"],int(r["start"])) for r in chosen} == {
                (w["sim"],w["start"]) for w in windows if w["phase"]=="test"}
            assert all(int(r["read_sites"])==480 and int(r["target_sites"])==7680 for r in chosen)
            for k in METHODS:
                def policy(row):
                    w = (0. if k=="no_read" else 1. if k=="full" else parameters["constant"]
                         if k=="constant" else expected_weight(proxy(row,k),parameters[k]))
                    loss = mse(row,w)
                    assert isclose(loss,float(row[k]),rel_tol=1e-11,abs_tol=1e-15)
                    return loss
                reference = results[name][shift]["mean_mse"][k]
                assert isclose(avg_re(chosen,policy),reference,rel_tol=1e-12)
            def oracle(row):
                squared = float(row["squared"])
                slope = float(row["linear"])
                w = min(1,max(0,slope/(2*squared))) if squared>0 else 0.
                return mse(row,w)

            no_read = results[name][shift]["mean_mse"]["no_read"]
            only_update_effect = avg_re(chosen,lambda r:float(r["squared"]))
            by_shift[shift] = dict(test_windows=len(chosen),
                                   hindsight_minimum_mse=float(avg_re(chosen,oracle)),
                                   hindsight_relative_improvement_over_no_read=float(1-avg_re(chosen,oracle)/no_read),
                                   mean_signal_energy_relative_to_baseline=float(only_update_effect/no_read),
                                   largest_forecast_rms=max(proxy(r,"forecast_cap") for r in chosen),
                                   largest_final_rms=max(proxy(r,"forecast_cap")*float(r["weight_forecast_cap"])
                                                         for r in chosen))
        model_summary[name] = by_shift
    result = dict(reynolds_counts={k:len(v) for k,v in condition.items()},models=model_summary)
    (ROOT/"foil_cap_check.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    check()
