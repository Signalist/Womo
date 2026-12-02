"""Calibrate the value of a paid panel using a nested table of future losses."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from forecast_followthrough import CHOICE, CONFIG, FUTURE, RESULTS, cohort, issue, later_losses, margins
from world import REGIMES, SYSTEMS

COUNT = 2048
# Preserve tie priority for conditional scores.
MODELS = ("joint", "frozen", "hip")


def prepare(system, config, first, seed, count=COUNT):
    data = cohort(system, first, count)
    masks = data["mask"][:, 1]
    hidden = ~masks.any(axis=1)
    rng = np.random.default_rng(seed)
    panel = np.stack([rng.choice(np.flatnonzero(row), 4, replace=False) for row in hidden])
    np.put_along_axis(hidden, panel, False, axis=1)
    common_mask = masks[:, :CHOICE+1]
    common_data = np.where(common_mask, data["noisy"][:, :CHOICE+1], 0)
    commands = data["a"][:, :FUTURE]
    issued = [issue(system, config, common_data[part], common_mask[part], commands[part])
              for part in (slice(i,i+256) for i in range(0,count,256))]
    initial, future = (np.concatenate(batch)[:, [1,0,2]] for batch in zip(*issued))
    sites = np.where(masks[:, CHOICE])[1].reshape(count, 4)
    observed = np.take_along_axis(common_data[:, CHOICE], sites, axis=1)
    expected = np.take_along_axis(initial[:, :, 0], sites[:, None], axis=2)
    prefix = (expected - observed[:, None])**2

    def complete(ids):
        chosen_sites = panel[ids]
        observed_extra = np.take_along_axis(data["noisy"][ids, CHOICE], chosen_sites, axis=1)
        expected_extra = np.take_along_axis(initial[ids, :, 0], chosen_sites[:, None], axis=2)
        return (prefix[ids].sum(2) + ((expected_extra - observed_extra[:, None])**2).sum(2))/8

    def score_future():
        return later_losses(data["x"][:, FUTURE], hidden, future)

    return prefix, panel, complete, score_future


def cell(model_loss):
    ratio = (model_loss[:, 1:]+1e-12)/(model_loss[:, :1]+1e-12)
    digits = np.searchsorted([.5,2.], ratio, side="right")
    return 3*digits[:, 0]+digits[:, 1]


def calibrate(preview, completed, loss):
    gain = loss[:, :1]-loss
    counts = np.zeros((9,9), int)
    sums = np.zeros((9,9,len(MODELS)))
    np.add.at(counts,(preview,completed),1)
    np.add.at(sums,(preview,completed),gain)
    row_counts = counts.sum(1,keepdims=True)
    row_mean = sums.sum(1)/np.maximum(1,row_counts)
    conditional = (sums+12*row_mean[:, None])/(counts[:, :, None]+12)
    frequency = counts/np.maximum(1,row_counts)
    before = np.einsum("ij,ijm->im",frequency,conditional)
    value = (frequency*conditional.max(axis=2)).sum(1)-before.max(axis=1)
    assert np.all(value >= -1e-13)
    return before,conditional,np.maximum(value,0),counts


def paired_intervals(losses, seed):
    names = ("fixed", "preview_value", "uniform", "margin", "current")
    clean = losses["value"]
    paired = np.column_stack([clean]+[losses[name] for name in names])
    n = len(clean)
    row = np.arange(n)
    strata = [row[(row%4==r)&((row>=n//2)==shift)] for shift in (False,True) for r in range(4)]
    rng = np.random.default_rng(seed)
    replicates = np.empty((20000,len(names)))
    for start in range(0,len(replicates),512):
        take = min(512,len(replicates)-start)
        sums = np.zeros((take,len(names)+1))
        for group in strata:
            draw = rng.choice(group,(take,len(group)),replace=True)
            sums += paired[draw].sum(axis=1)
        replicates[start:start+take] = 1-sums[:, :1]/sums[:, 1:]
    effect = 1-paired[:, 0].mean()/paired[:, 1:].mean(0)
    intervals = np.quantile(replicates,[.0125,.9875],axis=0).T
    return {n:dict(reduction=float(r),interval=interval.tolist(),
                   passes=bool(r>=.05 and interval[0]>0))
            for n,r,interval in zip(names,effect,intervals)}


def replay(system, index, config):
    prefix, _, pay, score = prepare(system,config,3700000,770011+index)
    rows = np.arange(COUNT)
    cal_loss = score()
    fixed = cal_loss.mean(0).argmin()
    before,after,value,counts = calibrate(cell(prefix.mean(2)),cell(pay(rows)),cal_loss)
    prefix,panel,pay,score = prepare(system,config,3710000,770021+index)
    preview = cell(prefix.mean(2))
    preview_model = before[preview].argmax(axis=1)
    priority = value[preview]
    b = COUNT//4
    old_preview, margin = margins(prefix)
    margin_paid = np.argsort(margin,kind="stable")[:b]
    selected = dict(value=np.argsort(-priority,kind="stable")[:b],
                    uniform=np.random.default_rng(448019+index).choice(COUNT,b,replace=False),
                    margin=margin_paid,current=margin_paid)
    models = {"fixed":np.full(COUNT,fixed),"preview_value":preview_model}
    bought_masks = {}
    for name,paid in selected.items():
        chosen = old_preview.copy() if name=="current" else preview_model.copy()
        observed = pay(paid)
        if name=="current":
            chosen[paid] = observed.argmin(1)
        else:
            chosen[paid] = after[preview[paid],cell(observed)].argmax(1)
        models[name] = chosen
        bought_masks[name] = np.isin(rows,paid)
    # The held-out hidden field and the unpaid panels enter only evaluator diagnostics.
    truth = score()
    all_panels = pay(rows)
    losses = {key:truth[rows,chosen] for key,chosen in models.items()}
    panel_scores = {key:float(all_panels[rows,chosen].mean()) for key,chosen in models.items()}
    possible_model = after[preview,cell(all_panels)].argmax(1)
    possible_gain = losses["preview_value"] - truth[rows,possible_model]
    attainable = np.sort(possible_gain[possible_gain>0])[::-1][:b].sum()/COUNT
    comparisons = paired_intervals(losses,771801+index)
    diagnostics = {}
    for key,chosen in models.items():
        changed = chosen != preview_model
        counts_gain = losses["preview_value"] - losses[key]
        diagnostics[key] = dict(mse=float(losses[key].mean()),current_panel_mse=panel_scores[key],
                                changes=int(changed.sum()),improves=int((counts_gain>0).sum()),
                                worsens=int((counts_gain<0).sum()))
    record = dict(fixed=MODELS[fixed],calibration_mse=dict(zip(MODELS,cal_loss.mean(0).tolist())),
                  calibration_cells=counts.tolist(),preview_model=before.argmax(1).tolist(),
                  completed_model=after.argmax(2).tolist(),estimated_values=value.tolist(),
                  observed_positive_value_windows=int((priority>1e-13).sum()),
                  policies=diagnostics,oracle_improvement_from_preview=float(attainable),
                  comparisons=comparisons,
                  passes=all(comparisons[k]["passes"] for k in ("fixed","preview_value")))
    with (RESULTS/f"forecast_value_{system}.csv").open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(["episode","omitted_term","regime","preview_cell","completed_cell","value_priority",
                         "margin","preview_winner","completed_winner","extra_sites"]+
                        [f"choice_{key}" for key in models]+[f"loss_{key}" for key in models]+
                        [f"bought_{key}" for key in bought_masks]+[f"future_{name}" for name in MODELS])
        complete_cells = cell(all_panels)
        for i in rows:
            writer.writerow([3710000+i,int(i>=COUNT//2),REGIMES[i%4],preview[i],complete_cells[i],
                             priority[i],margin[i],old_preview[i],all_panels[i].argmin(),
                             " ".join(map(str,panel[i]))]+[v[i] for v in models.values()]+
                            [v[i] for v in losses.values()]+[int(v[i]) for v in bought_masks.values()]+
                            truth[i].tolist())
    return record


def main():
    assets = json.loads((CONFIG/"forecast_followthrough_assets.json").read_text())
    for path,digest in assets.items():
        assert sha256(Path(path).read_bytes()).hexdigest()==digest, path
    config = json.loads(Path("configs/selected.json").read_text())
    results = {}
    for index,system in enumerate(SYSTEMS):
        print(f"Replaying {system}",flush=True)
        results[system] = replay(system,index,config[system])
    (RESULTS/"forecast_value.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
