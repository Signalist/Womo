"""Use the shared sparse audit to choose a policy for measured frequency selection."""
import argparse
import json
import numpy as np
import pandas as pd
from forcing_duration import CONFIG, CONFIG_FILE, read, record_id, seal_scouts, measure
from selection_rules import check_lock, inputs, sha
from wake_stats import OUT


SCENE = "controlled_cylinder"
FREQUENCIES = (0.5, 0.8, 1.3)
FIXED = {f"fixed-{f:.1f}": f for f in FREQUENCIES}
LOCK = OUT/"forcing_decision_loss_lock.json"


WINDOWS = CONFIG/"forcing_decision_loss_windows.json"
PREFIX = "forcing_decision_loss"


def choose_windows():
    previous = read(CONFIG_FILE)
    early = read(CONFIG/"controlled_cylinder_selection_windows.json")
    result = []
    for re in sorted({r["re"] for r in previous}):
        old = [r for r in early if record_id(r["sim"])[0]==re]
        old_duration = [r for r in previous if r["re"]==re]
        blocked = [(r["start"],r["start"]+20) for r in old]
        blocked.extend((r["start"],r["start"]+420) for r in old_duration)
        calibration_end = max(r["start"]+20 for r in old if r["phase"]=="cal")
        length = 20 if re==7125 else 420
        if length==20:
            assert all(any(s+420>left and s<right for left,right in blocked)
                       for s in range(calibration_end,3990-420+1))
        start = next(s for s in range(3500,calibration_end-1,-100)
                     if s+length<=3990 and all(s+length<=left or s>=right for left,right in blocked))
        phase = int(np.random.default_rng([14312,re]).integers(16))
        result.extend({**r,"start":start,"phase":phase,"future_frames":5 if length==20 else 400} for r in old_duration)
    text = json.dumps(result,indent=2)+"\n"
    if WINDOWS.exists() and WINDOWS.read_text()!=text:
        raise ValueError("Existing decision-loss test windows conflict with the design")
    WINDOWS.write_text(text)
    return result


def policy_options(predictions):
    """Issue the frequency choice before joining a table containing measured outcomes."""
    cols = ["re", "window", "model", "setting"]
    forecasts = predictions.groupby(cols, as_index=False).pred_v2.mean()
    ordered = forecasts.sort_values(["re", "window", "model", "pred_v2", "setting"])
    choices = ordered.drop_duplicates(cols[:-1])[cols].copy()
    menus = forecasts[["re", "window"]].drop_duplicates()
    constants = [menus.assign(model=policy, setting=freq) for policy, freq in FIXED.items()]
    return pd.concat([choices, *constants], ignore_index=True)


def freeze():
    source = inputs(SCENE,"cal")
    data = pd.read_csv(source)
    observed = data[data.branch=="O"]
    counts = observed.groupby(["re","window","setting","model"]).size()
    assert counts.eq(15).all() and len(counts)==10*3*4
    choices = policy_options(observed[["re","window","model","setting","pred_v2"]])
    labels = observed[observed.phase==observed.audit][["re","window","setting","audit","true_v2"]].drop_duplicates()
    assert len(labels)==10*3 and labels.groupby(["re","window"]).audit.nunique().eq(1).all()
    costs = choices.merge(labels, on=["re","window","setting"], validate="many_to_one")
    assert len(costs)==10*7
    costs.to_csv(OUT/"forcing_decision_loss_calibration.csv",index=False)
    pref = [*FIXED, "persistence", *sorted(set(choices.model)-set(FIXED)-{"persistence"})]
    old = check_lock(SCENE)
    selected = {}
    folds = []
    for re in sorted(costs.re.unique()):
        mean = costs[costs.re!=re].groupby("model").true_v2.mean()
        selected[str(re)] = min(pref, key=mean.__getitem__)
        folds.extend(dict(re=re,policy=name,audited_cost=mean[name],selected=name==selected[str(re)]) for name in pref)
    table = OUT/"forcing_decision_loss_folds.csv"
    pd.DataFrame(folds).to_csv(table,index=False)
    equivalents = [rule for rule in old[next(iter(old))] if all(old[k][rule]==[p,"O"] for k,p in selected.items())]
    if set(selected.values())=={"fixed-0.5"}:
        equivalents.append("low_frequency")
    payload = dict(selected=selected,equivalent_existing_rules=equivalents,calibration_sha256=sha(source),
                   fold_cost_sha256=sha(table))
    text = json.dumps(payload,indent=2,sort_keys=True)+"\n"
    if LOCK.exists() and LOCK.read_text()!=text:
        raise ValueError("The sealed direct-loss rule conflicts with this calibration")
    LOCK.write_text(text)
    print(text)


def checked_choices():
    sealed=read(LOCK)
    assert sealed["calibration_sha256"]==sha(inputs(SCENE,"cal"))
    assert sealed["fold_cost_sha256"]==sha(OUT/"forcing_decision_loss_folds.csv")
    rules=check_lock(SCENE)
    for re,policy in sealed["selected"].items():
        rules[re]["direct_loss"]=[policy,"O"]
    return rules


FREQUENCY_LOCK = OUT/"forcing_decision_loss_frequencies.json"


def scout():
    rules=checked_choices()
    seal_scouts(choose_windows(),rules,WINDOWS,PREFIX,FREQUENCY_LOCK)


def outcomes():
    checked_choices()
    measure(choose_windows(),WINDOWS,PREFIX,FREQUENCY_LOCK)


def statistics():
    policies=checked_choices()
    early=pd.read_csv(inputs(SCENE,"test"))
    obs=early[early.branch=="O"]
    pre=policy_options(obs[["re","window","model","setting","pred_v2"]])
    targets=obs.groupby(["re","window","setting"],as_index=False).true_v2.mean()
    targets["best_v2"]=targets.groupby(["re","window"]).true_v2.transform("min")
    historical=pre[pre.apply(lambda r: r.model==policies[str(r.re)]["direct_loss"][0],axis=1)]
    historical=historical.merge(targets,on=["re","window","setting"],validate="one_to_one")
    assert len(historical)==30
    historical["regret"]=historical.true_v2-historical.best_v2
    historical.to_csv(OUT/f"{PREFIX}_historical.csv",index=False)

    sealed=read(FREQUENCY_LOCK)
    files=[WINDOWS,OUT/f"{PREFIX}_scout_hashes.csv",OUT/f"{PREFIX}_predictions.csv"]
    assert [sealed[k] for k in ("windows_sha256","scout_sha256","forecast_sha256")]==list(map(sha,files))
    outcomes=pd.read_csv(OUT/f"{PREFIX}_outcomes.csv")
    assert len(outcomes)==57 and not outcomes.duplicated(["re","frames","frequency"]).any()
    records=[]
    for (re,frames),group in outcomes.groupby(["re","frames"]):
        truth=group.set_index("frequency").v2
        assert set(truth.index)==set(FREQUENCIES)
        for rule,frequency in sealed["selected"][str(re)].items():
            records.append(dict(re=re,frames=frames,rule=rule,frequency=frequency,v2=truth[frequency],
                                best_v2=truth.min(),regret=truth[frequency]-truth.min(),
                                correct=bool(truth[frequency]==truth.min())))
    decisions=pd.DataFrame(records)
    decisions.to_csv(OUT/f"{PREFIX}_decisions.csv",index=False)
    summary=decisions.groupby(["frames","rule"]).agg(re_count=("re","nunique"),correct=("correct","sum"),
                                                   mean_regret=("regret","mean"),mean_best=("best_v2","mean"))
    summary["relative_regret"]=summary.mean_regret/summary.mean_best
    summary.to_csv(OUT/f"{PREFIX}_means.csv")
    primary=decisions[decisions.frames==5].pivot(index="re",columns="rule",values="regret")
    delta=(primary.direct_loss-primary.absolute_error).to_numpy()
    assert len(delta)==10 and summary.loc[(400,"direct_loss"),"re_count"]==9
    rng=np.random.default_rng(114317)
    lo,hi=np.quantile(rng.choice(delta,size=(60000,10)).mean(axis=1),[.025,.975])
    result=dict(re=10,direct_minus_field_error_regret=float(delta.mean()),lower=float(lo),upper=float(hi),
                lower_regret=int((delta<0).sum()),higher_regret=int((delta>0).sum()),ties=int((delta==0).sum()),
                historical_direct_correct=int((historical.regret==0).sum()),historical_menus=len(historical))
    (OUT/f"{PREFIX}_contrast.json").write_text(json.dumps(result,indent=2)+"\n")
    print(summary.to_string(),result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes={"lock":freeze,"windows":choose_windows,"scout":scout,"outcomes":outcomes,"stats":statistics}
    parser.add_argument("mode",choices=modes)
    modes[parser.parse_args().mode]()
