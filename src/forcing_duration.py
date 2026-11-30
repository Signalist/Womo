"""Seal frequency choices from scouting observations, then open independent future physical outcomes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from selection_data import CONFIG, DATASET, fetch, read, record_id
from selection_rules import check_lock, sha
from wake_stats import OUT

SCENE = "controlled_cylinder"
CONFIG_FILE = CONFIG/"forcing_duration_windows.json"
FOLDER = Path("data/forcing_duration")
PREDICTIONS = OUT/"forcing_duration_predictions.csv"
INPUTS = OUT/"forcing_duration_scout_hashes.csv"
LOCK = OUT/"forcing_duration_lock.json"
STRIDE = 64*128*4


def field(row, key, after, count):
    dest = FOLDER/f"{row['sim'][:-3]}-{row['start']+after}-{count}-{key}.bin"
    offset = row[key+"_origin"]+(row["start"]+after)*STRIDE
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        payload = fetch(DATASET+row["file"], STRIDE*count, (offset,row["file_size"]))
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(payload)
        tmp.replace(dest)
    raw = dest.read_bytes()
    assert len(raw)==STRIDE*count
    return np.frombuffer(raw,"<f4").reshape(count,64,128),hashlib.sha256(raw).hexdigest()


def check_windows():
    rows = read(CONFIG_FILE)
    old = read(CONFIG/"controlled_cylinder_selection_windows.json")
    assert len(rows)==30
    for re in sorted({r["re"] for r in rows}):
        group = [r for r in rows if r["re"]==re]
        assert {record_id(r["sim"])[1] for r in group}=={.5,.8,1.3}
        starts={r["start"] for r in group}
        assert len(starts)==1 and len({r["phase"] for r in group})==1
        start=starts.pop()
        used=[r for r in old if record_id(r["sim"])[0]==re]
        assert all(start+420<=r["start"] or start>=r["start"]+20 for r in used)
        assert start>=max(r["start"]+20 for r in used if r["phase"]=="cal") and start+420<=3990
    return rows


def mask(row):
    y,x=np.indices((64,128))
    return ((y%4)*4+x%4)==row["phase"]


def seal_scouts(rows, choices, windows_file, prefix, lock_path):
    import torch
    from selection_forecasts import Operator,predictions
    torch.set_num_threads(2)
    inputs=OUT/f"{prefix}_scout_hashes.csv"
    predictions_path=OUT/f"{prefix}_predictions.csv"
    def load(row):
        u,hu=field(row,"u",0,15)
        v,hv=field(row,"v",0,15)
        return np.stack([u,v],axis=-1),dict(sim=row["sim"],start=row["start"],u_sha256=hu,v_sha256=hv)
    with ThreadPoolExecutor(4) as pool:
        scouts=list(pool.map(load,rows))
    pd.DataFrame([s[1] for s in scouts]).to_csv(inputs,index=False)
    models={}
    scored=[]
    for r,(uv,_) in zip(rows,scouts):
        re,f=record_id(r["sim"])
        observed=mask(r)
        prefix=np.pad(uv[:10],[(0,0),(0,0),(0,0),(0,1)])
        scores={"past_mean":np.square(uv[:10,~observed,1].astype(float)).mean()}
        requested=choices[str(re)]
        for name in sorted({s[0] for s in requested.values() if not s[0].startswith("fixed-")}):
            if name not in models:
                models[name]=Operator(SCENE,name,(10,64,128))
            forecast=predictions(models[name],prefix,uv[10:15,observed],observed,(re,f))
            for rule,(model,branch) in requested.items():
                if name==model:
                    scores[rule]=np.square(forecast[branch][:,~observed,1].astype(float)).mean()
        for rule,value in scores.items():
            scored.append(dict(re=re,frequency=f,rule=rule,forecast_v2=value))
    predictions_frame=pd.DataFrame(scored).sort_values(["re","rule","frequency"])
    predictions_frame.to_csv(predictions_path,index=False)
    selections={}
    for re,part in predictions_frame.groupby("re"):
        selections[str(re)]={rule:float(g.loc[g.forecast_v2.idxmin(),"frequency"]) for rule,g in part.groupby("rule")}
        for rule,(policy,_) in choices[str(re)].items():
            if policy.startswith("fixed-"):
                frequency=float(policy.removeprefix("fixed-"))
                assert frequency in part.frequency.unique()
                selections[str(re)][rule]=frequency
        selections[str(re)]["low_frequency"]=.5
    payload=dict(windows_sha256=sha(windows_file),scout_sha256=sha(inputs),forecast_sha256=sha(predictions_path),selected=selections)
    text=json.dumps(payload,indent=2,sort_keys=True)+"\n"
    if lock_path.exists() and text!=lock_path.read_text():
        raise ValueError("Scout forecasts differ from the previous lock")
    lock_path.write_text(text)
    print(selections)


def lock():
    seal_scouts(check_windows(),check_lock(SCENE),CONFIG_FILE,"forcing_duration",LOCK)


def measure(rows, windows_file, prefix, lock_path):
    sealed=read(lock_path)
    files=(windows_file,OUT/f"{prefix}_scout_hashes.csv",OUT/f"{prefix}_predictions.csv")
    assert [sealed[k] for k in ("windows_sha256","scout_sha256","forecast_sha256")]==list(map(sha,files))
    def compute(r):
        length=r.get("future_frames",400)
        v,checksum=field(r,"v",15,length)
        hidden=v[:,~mask(r)].astype(float)
        re,f=record_id(r["sim"])
        return [dict(re=re,frequency=f,start=r["start"],frames=n,v2=np.square(hidden[:n]).mean(),sha256=checksum)
                for n in sorted({5,length})]
    with ThreadPoolExecutor(4) as pool:
        measured=[x for result in pool.map(compute,rows) for x in result]
    pd.DataFrame(measured).to_csv(OUT/f"{prefix}_outcomes.csv",index=False)


def outcomes():
    measure(check_windows(),CONFIG_FILE,"forcing_duration",LOCK)
    summarize()


def summarize():
    sealed=read(LOCK)
    assert [sealed[k] for k in ("windows_sha256","scout_sha256","forecast_sha256")]==list(map(sha,(CONFIG_FILE,INPUTS,PREDICTIONS)))
    data=pd.read_csv(OUT/"forcing_duration_outcomes.csv")
    assert len(data)==60 and not data.duplicated(["re","frequency","frames"]).any()
    decisions=[]
    for (re,n),g in data.groupby(["re","frames"]):
        truth=g.set_index("frequency").v2.sort_index()
        for rule,chosen in sealed["selected"][str(re)].items():
            decisions.append(dict(re=re,frames=n,rule=rule,frequency=chosen,best_frequency=truth.idxmin(),
                                  v2=truth[chosen],best_v2=truth.min(),regret=truth[chosen]-truth.min(),
                                  correct=int(chosen==truth.idxmin())))
    df=pd.DataFrame(decisions)
    df.to_csv(OUT/"forcing_duration_decisions.csv",index=False)
    summary=df.groupby(["frames","rule"])[["v2","best_v2","regret","correct"]].mean()
    summary["relative_regret"]=summary.regret/summary.best_v2
    summary.to_csv(OUT/"forcing_duration_means.csv")
    print(summary.to_string())
    wide=df.pivot(index="re",columns=["frames","rule"],values="regret")
    diff=wide[(400,"absolute_gain")]-wide[(400,"absolute_error")]
    oracle=df.drop_duplicates(["re","frames"]).pivot(index="re",columns="frames",values="best_frequency")
    rng=np.random.default_rng(38395)
    draws=rng.choice(diff.to_numpy(),size=(60000,len(diff))).mean(axis=1)
    nonzero=int((diff!=0).sum())
    report=dict(n_re=len(diff),long_regret_difference=float(diff.mean()),
                percentile_interval=np.quantile(draws,[.025,.975]).tolist(),
                positive=int((diff>0).sum()),negative=int((diff<0).sum()),tied=int((diff==0).sum()),
                exact_sign_pvalue=binomtest(int((diff>0).sum()),nonzero).pvalue if nonzero else 1.,
                oracle_changes=int((oracle[5]!=oracle[400]).sum()))
    (OUT/"forcing_duration_contrast.json").write_text(json.dumps(report,indent=2)+"\n")
    diff.rename("gain_minus_error_regret_400").to_csv(OUT/"forcing_duration_pairs.csv")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["lock","outcomes","stats"])
    mode=p.parse_args().mode
    {"lock":lock,"outcomes":outcomes,"stats":summarize}[mode]()
