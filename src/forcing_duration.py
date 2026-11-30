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


def lock():
    import torch
    from selection_forecasts import Operator,predictions
    torch.set_num_threads(2)
    rows=check_windows()
    choices=check_lock(SCENE)
    def load(row):
        u,hu=field(row,"u",0,15)
        v,hv=field(row,"v",0,15)
        return np.stack([u,v],axis=-1),dict(sim=row["sim"],start=row["start"],u_sha256=hu,v_sha256=hv)
    with ThreadPoolExecutor(4) as pool:
        scouts=list(pool.map(load,rows))
    pd.DataFrame([s[1] for s in scouts]).to_csv(INPUTS,index=False)
    models={}
    scored=[]
    for r,(uv,_) in zip(rows,scouts):
        re,f=record_id(r["sim"])
        observed=mask(r)
        prefix=np.pad(uv[:10],[(0,0),(0,0),(0,0),(0,1)])
        scores={"past_mean":np.square(uv[:10,~observed,1].astype(float)).mean()}
        requested=choices[str(re)]
        for name in sorted({s[0] for s in requested.values()}):
            if name not in models:
                models[name]=Operator(SCENE,name,(10,64,128))
            forecast=predictions(models[name],prefix,uv[10:15,observed],observed,(re,f))
            for rule,(model,branch) in requested.items():
                if name==model:
                    scores[rule]=np.square(forecast[branch][:,~observed,1].astype(float)).mean()
        for rule,value in scores.items():
            scored.append(dict(re=re,frequency=f,rule=rule,forecast_v2=value))
    predictions_frame=pd.DataFrame(scored).sort_values(["re","rule","frequency"])
    predictions_frame.to_csv(PREDICTIONS,index=False)
    selections={}
    for re,part in predictions_frame.groupby("re"):
        selections[str(re)]={rule:float(g.loc[g.forecast_v2.idxmin(),"frequency"]) for rule,g in part.groupby("rule")}
        selections[str(re)]["low_frequency"]=.5
    payload=dict(windows_sha256=sha(CONFIG_FILE),scout_sha256=sha(INPUTS),forecast_sha256=sha(PREDICTIONS),selected=selections)
    text=json.dumps(payload,indent=2,sort_keys=True)+"\n"
    if LOCK.exists() and text!=LOCK.read_text():
        raise ValueError("Scout forecasts differ from the previous lock")
    LOCK.write_text(text)
    print(selections)


def outcomes():
    sealed=read(LOCK)
    assert [sealed[k] for k in ("windows_sha256","scout_sha256","forecast_sha256")]==list(map(sha,(CONFIG_FILE,INPUTS,PREDICTIONS)))
    def compute(r):
        v,checksum=field(r,"v",15,400)
        hidden=v[:,~mask(r)].astype(float)
        re,f=record_id(r["sim"])
        return [dict(re=re,frequency=f,start=r["start"],frames=n,v2=np.square(hidden[:n]).mean(),sha256=checksum)
                for n in (5,400)]
    with ThreadPoolExecutor(4) as pool:
        rows=[x for result in pool.map(compute,check_windows()) for x in result]
    pd.DataFrame(rows).to_csv(OUT/"forcing_duration_outcomes.csv",index=False)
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
