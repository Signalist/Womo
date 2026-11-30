"""Lock model choices from sparse calibration scores and evaluate the sealed decisions."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from selection_data import SCENES
from wake_stats import OUT

KEYS=["sim","re","setting","window","start","model","branch"]
RULES=("absolute_gain","fractional_gain","absolute_error","choose_restart")


def inputs(scene,phase):
    return OUT/f"{scene}_selection_{phase}.csv.gz"


def locked_path(scene):
    return OUT/f"{scene}_selection_lock.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(df,sparse):
    if sparse:
        df=df[df.phase==df.audit]
    assert df.groupby(KEYS).size().eq(1 if sparse else 15).all()
    v=df.groupby(KEYS,as_index=False).agg({"sse":"sum","count":"sum","energy":"sum","pred_v2":"mean","true_v2":"mean"})
    v["mse"]=v.sse/v["count"]
    return v


def risk_table(s):
    w=s.pivot(index=["sim","re","setting","window","start","model"],columns="branch",values="mse").reset_index()
    assert (w.S>0).all()
    w["absolute_gain"]=w.S-w.O
    w["fractional_gain"]=w.absolute_gain/w.S
    w["absolute_error"]=w.O
    fields=["B","S","O","absolute_gain","fractional_gain","absolute_error"]
    return w.groupby(["model","re","sim"])[fields].mean().groupby(level=["model","re"]).mean().groupby(level="model").mean()


def pick(table):
    chosen={}
    order=table.sort_index()
    for rule in RULES[:-1]:
        m=order[rule].idxmin() if rule=="absolute_error" else order[rule].idxmax()
        chosen[rule]=[m,"O"]
    _,branch,model=min((row[b],b,m) for m,row in order.iterrows() for b in ("B","O"))
    chosen["choose_restart"]=[model,branch]
    return chosen


def freeze(scene):
    p=inputs(scene,"cal")
    s=scores(pd.read_csv(p),True)
    folds={"global":s} if scene=="foil" else {str(r):s[s.re!=r] for r in sorted(s.re.unique())}
    decisions={};tables=[]
    for key,cal in folds.items():
        t=risk_table(cal)
        decisions[key]=pick(t)
        tables.append(t.reset_index().assign(fold=key))
    arr=OUT/f"{scene}_selection_calibration.csv"
    pd.concat(tables,ignore_index=True).to_csv(arr,index=False)
    payload=dict(calibration_sha256=sha(p),audit_table_sha256=sha(arr),choices=decisions)
    text=json.dumps(payload,sort_keys=True,indent=2)+"\n"
    dest=locked_path(scene)
    if dest.exists() and dest.read_text()!=text:
        raise ValueError("The existing lock conflicts with the calibration inputs")
    dest.write_text(text)
    print(json.dumps(decisions,sort_keys=True))


def check_lock(scene):
    lock=json.loads(locked_path(scene).read_text())
    assert lock["calibration_sha256"]==sha(inputs(scene,"cal"))
    assert lock["audit_table_sha256"]==sha(OUT/f"{scene}_selection_calibration.csv")
    return lock["choices"]


def condition_means(s):
    g=s.groupby(["model","branch","re","sim"],as_index=False).mse.mean()
    return g.groupby(["model","branch","re"]).mse.mean().unstack("re")


def foil():
    choices=check_lock("foil")["global"]
    df=pd.read_csv(inputs("foil","test"));s=scores(df,False)
    w=condition_means(s)
    per_record=s.groupby(["re","sim","setting","model","branch"]).mse.mean().unstack(["model","branch"])
    selected=pd.DataFrame({rule:per_record[tuple(option)] for rule,option in choices.items()})
    selected.to_csv(OUT/"foil_selection_by_recording.csv")
    ranking=w.mean(axis=1).rename("hidden_mse").to_frame()
    cal=pd.read_csv(OUT/"foil_selection_calibration.csv").set_index("model")
    ranking["calibration_mse"]=[cal.loc[m,b] for m,b in ranking.index]
    ranking["hidden_rmse_pooled"]=np.sqrt(ranking.hidden_mse)
    ranking["mean_window_rmse"]=condition_means(s.assign(mse=np.sqrt(s.mse))).mean(axis=1)
    base=ranking.loc[("persistence","O"),"hidden_mse"]
    ranking["mse_skill_vs_persistence"]=1-ranking.hidden_mse/base
    ranking.reset_index().to_csv(OUT/"foil_selection_ranking.csv",index=False)
    rows=[]
    for rule,(m,b) in choices.items():
        risk=w.loc[(m,b)].mean()
        best=ranking.loc[(slice(None),"O"),"hidden_mse"].min() if rule!="choose_restart" else ranking.loc[(slice(None),["B","O"]),"hidden_mse"].min()
        rows.append(dict(rule=rule,model=m,branch=b,hidden_mse=risk,rmse=np.sqrt(risk),
                         relative_rmse=np.sqrt(risk/base),hindsight_regret=risk-best))
    pd.DataFrame(rows).to_csv(OUT/"foil_selection_decisions.csv",index=False)
    pairs=[("absolute_gain","absolute_error"),("fractional_gain","absolute_error"),("absolute_error","choose_restart")]
    rng=np.random.default_rng(43175)
    ids=rng.integers(w.shape[1],size=(60000,w.shape[1]))
    details=[]
    for a,b in pairs:
        first=w.loc[tuple(choices[a])].to_numpy(); second=w.loc[tuple(choices[b])].to_numpy()
        d=first-second
        dd=d[ids].mean(1); denominator=second[ids].mean(1)
        lo,hi=np.quantile(dd,[.025/3,1-.025/3])
        rl,rh=np.quantile(dd/denominator,[.025/3,1-.025/3])
        details.append(dict(rule=a,reference=b,regret_difference=d.mean(),lower=lo,upper=hi,relative=d.mean()/second.mean(),
                            relative_lower=rl,relative_upper=rh,positive_re=int((d>0).sum()),n_re=len(d)))
    print(pd.DataFrame(details).to_string(index=False))
    pd.DataFrame(details).to_csv(OUT/"foil_selection_contrasts.csv",index=False)
    # Uniformly changing the audit phase in each historical window without changing any forecast.
    data=pd.read_csv(inputs("foil","cal"))
    audit_scores=scores(data,True)
    leave_one=[]
    for omitted in sorted(audit_scores.re.unique()):
        shortened=risk_table(audit_scores[audit_scores.re!=omitted])
        for rule,(m,b) in pick(shortened).items():
            leave_one.append(dict(omitted_re=omitted,rule=rule,model=m,branch=b,heldout_mse=w.loc[(m,b)].mean()))
    pd.DataFrame(leave_one).to_csv(OUT/"foil_selection_calibration_sensitivity.csv",index=False)
    scale=[]
    for subset,frame in (("calibration_audit",audit_scores),("heldout_grid",s)):
        mse=risk_table(frame)
        rmse=risk_table(frame.assign(mse=np.sqrt(frame.mse)))
        for model in mse.index:
            a=mse.loc[model]; b=rmse.loc[model]
            scale.append(dict(subset=subset,model=model,absolute_mse_gain=a.absolute_gain,
                              mean_fractional_mse_gain=a.fractional_gain,
                              pooled_fractional_mse_gain=a.absolute_gain/a.S,
                              pooled_rmse_gain=np.sqrt(a.S)-np.sqrt(a.O),
                              mean_window_rmse_gain=b.absolute_gain,
                              mean_fractional_rmse_gain=b.fractional_gain))
    pd.DataFrame(scale).to_csv(OUT/"foil_model_gain_scale.csv",index=False)
    # Vary the common offset from the refresh phase across all calibration windows.
    # These 15 deterministic schedules are a sensitivity, not independent trials.
    sensitivity=[]
    for offset in range(15):
        tmp=data.copy()
        tmp["audit"]=(tmp.refresh+1+offset)%16
        for rule,(m,b) in pick(risk_table(scores(tmp,True))).items():
            sensitivity.append(dict(offset=offset+1,rule=rule,model=m,branch=b,heldout_mse=w.loc[(m,b)].mean()))
    pd.DataFrame(sensitivity).to_csv(OUT/"foil_selection_phases.csv",index=False)


def forcing():
    choices=check_lock("controlled_cylinder")
    s=scores(pd.read_csv(inputs("controlled_cylinder","test")),False)
    rows=[]
    forecast_rows=[]
    for (re,i),g in s.groupby(["re","window"]):
        options=dict(choices[str(re)])
        options["persistence"]=["persistence","O"]
        truth=g.groupby("setting").true_v2.first().sort_index()
        assert len(truth)==3
        for k,group in g.groupby("setting"):
            np.testing.assert_allclose(group.true_v2,truth[k],atol=1e-12)
        for (model,branch), forecasts in g[g.branch.isin(["B","O"])].groupby(["model","branch"]):
            ordered=forecasts.sort_values("setting")
            frequency=ordered.loc[ordered.pred_v2.idxmin(),"setting"]
            forecast_rows.append(dict(re=re,window=i,model=model,branch=branch,mean_mse=ordered.mse.mean(),
                                      frequency=frequency,regret=truth[frequency]-truth.min()))
        low=truth.index.min()
        for rule in [*options,"low_frequency","hindsight"]:
            if rule in options:
                m,b=options[rule]
                estimates=g[(g.model==m)&(g.branch==b)].set_index("setting").sort_index().pred_v2
                freq=estimates.idxmin()
                tie=int((estimates==estimates.min()).sum()>1)
                rank=estimates.rank().corr(truth.rank())
            else:
                m,b="",""
                freq=low if rule=="low_frequency" else truth.idxmin()
                rank=np.nan;tie=int((truth==truth.min()).sum()>1) if rule=="hindsight" else 0
            rows.append(dict(re=re,window=i,rule=rule,model=m,branch=b,frequency=freq,
                             true_best=truth.idxmin(),actual_v2=truth[freq],best_v2=truth.min(),
                             regret=truth[freq]-truth.min(),correct=int(freq==truth.idxmin()),tie=tie,rank_r=rank))
    decisions=pd.DataFrame(rows)
    decisions.to_csv(OUT/"forcing_menu_decisions.csv",index=False)
    summary=decisions.groupby("rule")[["actual_v2","best_v2","regret","correct","rank_r","tie"]].mean()
    summary.to_csv(OUT/"forcing_menu_means.csv")
    print(summary.to_string())
    decisions.groupby(["re","rule"])[["regret","correct","actual_v2","best_v2"]].mean().to_csv(OUT/"forcing_menu_by_re.csv")
    errors=pd.DataFrame(forecast_rows)
    errors.to_csv(OUT/"forcing_menu_model_errors.csv",index=False)
    matched=decisions[decisions.rule.isin(RULES)].merge(errors,on=["re","window","model","branch"],
                                                        suffixes=("","_check"),validate="many_to_one")
    np.testing.assert_allclose(matched.regret,matched.regret_check,rtol=0,atol=1e-14)
    wide=matched.pivot(index=["re","window"],columns="rule",values=["mean_mse","regret","frequency"])
    comparisons=[]
    for rule in ("absolute_gain","fractional_gain","choose_restart"):
        error=wide.mean_mse[rule]-wide.mean_mse.absolute_error
        regret=wide.regret[rule]-wide.regret.absolute_error
        comparisons.append(dict(rule=rule,reference="absolute_error",menus=len(wide),
                                different_frequency=int((wide.frequency[rule]!=wide.frequency.absolute_error).sum()),
                                mean_mse_difference=error.mean(),mean_regret_difference=regret.mean(),
                                same_order=int((error*regret>0).sum()),opposite_order=int((error*regret<0).sum()),
                                tied_order=int((error*regret==0).sum())))
    pd.DataFrame(comparisons).to_csv(OUT/"forcing_menu_disagreement.csv",index=False)
    menu=s.groupby(["re","setting","window"],as_index=False).agg(true_v2=("true_v2","first"),start=("start","first"))
    spread=menu.groupby(["re","window"]).start.agg(["min","max"])
    spread["spread_frames"]=spread["max"]-spread["min"]
    spread.to_csv(OUT/"forcing_menu_clocks.csv")
    menu.to_csv(OUT/"forcing_menu_truth.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scene",choices=SCENES);p.add_argument("stage",choices=["lock","report"])
    args=p.parse_args()
    if args.stage=="lock":freeze(args.scene)
    elif args.scene=="foil":foil()
    else:forcing()
