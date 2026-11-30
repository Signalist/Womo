"""Use the shared sparse audit to choose a policy for measured frequency selection."""
import argparse
import json
import numpy as np
import pandas as pd
from forcing_duration import CONFIG, CONFIG_FILE, read, record_id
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


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["lock","windows"])
    mode=parser.parse_args().mode
    (freeze if mode=="lock" else choose_windows)()
