"""Forecast, seal decisions, then score the separate frequency experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json

import numpy as np
import pandas as pd

from selection_data import CONFIG,read
from selection_rules import sha
from wake_stats import OUT

WINDOWS = CONFIG/"new_menu_windows.json"
LOCK = OUT/"new_menu_lock.json"
HORIZONS = (5,400,1000)
MODELS = ("persistence","deeponet-finetune","deeponet-numerical","deeponet-real")
FREQ = (.6,.9,1.2)


def path(split,stage):
    return OUT/f"new_menu_{split}_{stage}.csv"


def acquire(split,scoring):
    import torch
    from menu_recordings import velocity
    from selection_forecasts import Operator,predictions
    if split=="test" and scoring:
        verify()
    torch.set_num_threads(2)
    models = {m:Operator("controlled_cylinder",m,(10,64,128)) for m in MODELS}
    y,x = np.indices((64,128))
    grid = (y%4)*4+x%4
    rows = [r for r in read(WINDOWS) if r["split"]==split]

    def process(r):
        u,hu = velocity(r,"u",0,15)
        v,hv = velocity(r,"v",0,15)
        uv = np.stack([u,v],axis=-1)
        prefix = np.pad(uv[:10],[(0,0),(0,0),(0,0),(0,1)])
        refresh = grid==r["phase"]
        label = grid==r["audit"] if split=="cal" else ~refresh
        base = dict(re=r["re"],frequency=r["frequency"],sim=r["sim"])
        if scoring:
            u,hyu = velocity(r,"u",15,5)
            v,hyv = velocity(r,"v",15,1000)
            truth = np.stack([u[:,label],v[:5,label]],axis=-1).astype(float)
            outcomes = [{**base,"frames":n,"cost":np.square(v[:n,label],dtype=float).mean(),
                         "u_hash":hyu,"v_hash":hyv} for n in HORIZONS]
        else:
            outcomes = []
        records = []
        for m,operator in models.items():
            p = predictions(operator,prefix,uv[10:15,refresh],refresh,(r["re"],r["frequency"]))
            record = dict(**base,model=m,scout_u=hu,scout_v=hv,
                          predicted_v2=np.square(p["O"][:,~refresh,1],dtype=float).mean())
            if scoring:
                for branch,forecast in p.items():
                    record[branch] = np.square(forecast[:,label]-truth).mean()
                change = p["O"][:,label].astype(float)-p["S"][:,label]
                record["change2"] = np.square(change).mean()
            records.append(record)
        return records,outcomes

    # Shared CPU inference is sequential; prefetch independent network ranges.
    requests = [(r,k,0,15) for r in rows for k in ("u","v")]
    if scoring:
        requests += [(r,k,15,n) for r in rows for k,n in (("u",5),("v",1000))]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda job: velocity(*job)[1],requests))
    evaluated = [process(r) for r in rows]
    records = pd.DataFrame([a for group,_ in evaluated for a in group])
    if scoring and split=="test":
        scouts = pd.read_csv(path(split,"scouts"))
        pd.testing.assert_frame_equal(records[scouts.columns],scouts,rtol=1e-12,atol=0)
    records.to_csv(path(split,"scores" if scoring else "scouts"),index=False)
    if scoring:
        pd.DataFrame([a for _,group in evaluated for a in group]).to_csv(path(split,"outcomes"),index=False)


def policy_menu(frame):
    columns = ["re","model","frequency"]
    choices = frame.sort_values(["re","model","predicted_v2","frequency"]).drop_duplicates(["re","model"])[columns]
    groups = frame[["re"]].drop_duplicates()
    return pd.concat([choices,*[groups.assign(model=f"fixed-{f}",frequency=f) for f in FREQ]],ignore_index=True)


def inputs():
    return [WINDOWS,path("cal","scores"),path("cal","outcomes"),path("test","scouts")]


def lock():
    cal = pd.read_csv(path("cal","scores"))
    cal["fractional"] = 1-cal.O/cal.S
    cal["gain"] = cal.S-cal.O
    costs = policy_menu(cal).merge(pd.read_csv(path("cal","outcomes")),on=["re","frequency"])
    scouts = policy_menu(pd.read_csv(path("test","scouts"))).set_index(["re","model"]).frequency
    pref = [*[f"fixed-{f}" for f in FREQ], *MODELS]
    pair_calls,selections = [],[]
    for re in sorted(cal.re.unique()):
        group = cal[cal.re!=re].groupby("model").mean(numeric_only=True)
        radius = np.sqrt(group.change2)
        low = (np.sqrt(group.S)-radius).clip(lower=0)
        high = np.sqrt(group.S)+radius
        for a,b in combinations(sorted(MODELS),2):
            gain = min((a,b),key=lambda m:(-group.loc[m,"fractional"],m))
            call = a if high[a]<low[b] else b if high[b]<low[a] else "abstain"
            pair_calls.append(dict(re=int(re),a=a,b=b,gain=gain,bound=call,
                low_a=low[a],high_a=high[a],low_b=low[b],high_b=high[b],
                blind=min((a,b),key=lambda m:(group.loc[m,"B"],m)),
                direct=min((a,b),key=lambda m:(group.loc[m,"O"],m))))
        options = {"persistence":"persistence","fixed_low":pref[0],"fractional_gain":group.fractional.idxmax(),
                   "absolute_gain":group.gain.idxmax()}
        for n in HORIZONS:
            risk = costs[(costs.re!=re)&(costs.frames==n)].groupby("model").cost.mean()
            options[f"direct_{n}"] = min(pref,key=lambda m:(risk[m],pref.index(m)))
        for rule,model in options.items():
            selections.append(dict(re=int(re),rule=rule,policy=model,frequency=float(scouts.loc[(re,model)])))
    payload = dict(inputs={p.name:sha(p) for p in inputs()},pairs=pair_calls,choices=selections)
    encoded = json.dumps(payload,indent=2,sort_keys=True)+"\n"
    if LOCK.exists() and LOCK.read_text()!=encoded:
        raise ValueError("Calibration or scouting decisions changed")
    LOCK.write_text(encoded)


def verify():
    sealed = read(LOCK)
    assert sealed["inputs"]=={p.name:sha(p) for p in inputs()}
    return sealed


def stats():
    sealed = verify()
    s = pd.read_csv(path("test","scores")).groupby(["re","model"]).O.mean()
    calls = []
    for p in sealed["pairs"]:
        winner = min((p["a"],p["b"]),key=lambda m:(s.loc[(p["re"],m)],m))
        for rule in ("bound","blind","direct"):
            pred = p[rule]
            calls.append({**{k:p[k] for k in ("re","a","b","gain")}, "rule":rule,"pick":pred,"winner":winner,
                          "status":"abstain" if pred=="abstain" else "correct" if pred==winner else "wrong",
                          "prediction":"abstain" if pred=="abstain" else "agreement" if pred==p["gain"] else "reversal"})
    calls = pd.DataFrame(calls)
    calls.to_csv(OUT/"new_menu_rank_calls.csv",index=False)
    counts = calls.groupby(["rule","prediction","status"]).size().rename("calls").reset_index()
    counts.to_csv(OUT/"new_menu_rank_counts.csv",index=False)
    y = pd.read_csv(path("test","outcomes"))
    y["best"] = y.groupby(["re","frames"]).cost.transform("min")
    d = pd.DataFrame(sealed["choices"]).merge(y,on=["re","frequency"])
    d["regret"] = d.cost-d.best
    d["hit"] = d.regret==0
    d.to_csv(OUT/"new_menu_decisions.csv",index=False)
    means = d.groupby(["frames","rule"]).agg(mean_cost=("cost","mean"),regret=("regret","mean"),
                                              best=("best","mean"),hits=("hit","sum")).reset_index()
    means["relative_regret"] = means.regret/means.best
    means.to_csv(OUT/"new_menu_means.csv",index=False)
    costs = d[d.frames==1000].pivot(index="re",columns="rule",values="cost")
    delta = (costs.direct_1000-costs.direct_5).to_numpy()
    rng = np.random.default_rng(74033)
    lo,hi = np.quantile(rng.choice(delta,(60000,len(delta))).mean(1),[.025,.975])
    print(counts.to_string(index=False),flush=True)
    contrast = dict(difference=delta.mean(),lower=lo,upper=hi,ties=int((delta==0).sum()),n=len(delta))
    (OUT/"new_menu_horizon_contrast.json").write_text(json.dumps(contrast,indent=2)+"\n")
    print(means[means.rule.isin(["persistence","direct_1000","direct_5","fixed_low"])].to_string(index=False),contrast)


if __name__=="__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("mode",choices=("cal","scout","lock","test","stats"))
    mode = arg.parse_args().mode
    if mode=="lock": lock()
    elif mode=="stats": stats()
    else: acquire("cal" if mode=="cal" else "test",mode!="scout")
