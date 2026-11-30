"""Use the shared sparse audit to choose a policy for measured frequency selection."""
import argparse
import json
import pandas as pd
from selection_rules import check_lock, inputs, sha
from wake_stats import OUT


SCENE = "controlled_cylinder"
FREQUENCIES = (0.5, 0.8, 1.3)
FIXED = {f"fixed-{f:.1f}": f for f in FREQUENCIES}
LOCK = OUT/"forcing_decision_loss_lock.json"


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
    parser.add_argument("mode",choices=["lock"])
    parser.parse_args()
    freeze()
