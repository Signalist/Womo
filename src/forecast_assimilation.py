"""Compare model choice with direct state updates using the same extra readings."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from forecast_followthrough import CHOICE, CONFIG, FUTURE, RESULTS, cohort, later_losses, margins
from forecast_value import cell, prepare
from observer import Filter, Physics
from world import N, REGIMES, SIGMA, SYSTEMS

SIZE = 1024
FIRST = 3720000


def joint_filter(system, config, data, layout_index=1):
    observer = Filter(Physics(system), len(data["x"]), "joint", **config["joint"])
    layout = data["mask"][:, layout_index]
    for time in range(CHOICE+1):
        mask = layout[:, time]
        prev = data["a"][:, time-1] if time else None
        observer.update(np.where(mask,data["noisy"][:, time],0),mask,prev)
    return observer


def panel_values(observer, plan, sites, target_mask):
    n = len(sites)
    dimension = observer.phys.dim
    covariance = observer.p
    rows = np.arange(n)[:, None]
    # The observed sites are u components of the augmented (u,v,gain) state.
    cross = covariance[rows,sites].transpose(0,2,1)
    innovation = cross[rows,sites]+SIGMA**2*np.eye(sites.shape[1])
    effect = np.linalg.solve(innovation,cross.transpose(0,2,1))
    state = observer.x.copy()
    forecast_jacobian = np.broadcast_to(np.eye(dimension+1),(n,dimension+1,dimension+1))
    for action in plan.T:
        state,jacobian = observer.phys.step(state,action,True)
        forecast_jacobian = jacobian@forecast_jacobian
    weights = target_mask.astype(float)/target_mask.sum(1,keepdims=True)
    if dimension>N:
        weights = np.column_stack((weights/2,np.full((n,N),1/(2*N))))
    traces = []
    for transform in (forecast_jacobian,np.broadcast_to(np.eye(dimension+1),forecast_jacobian.shape)):
        projected = transform[:, :dimension]@cross
        correction = transform[:, :dimension]@effect.transpose(0,2,1)
        traces.append((weights*np.sum(projected*correction,axis=2)).sum(1))
        explicit = transform[:8, :dimension]@(cross[:8]@effect[:8])@transform[:8, :dimension].transpose(0,2,1)
        check = (weights[:8]*np.diagonal(explicit,axis1=1,axis2=2)).sum(1)
        assert np.allclose(traces[-1][:8],check,rtol=1e-12,atol=1e-14)
    return traces


def evaluate(system, index, config, table):
    data = cohort(system,FIRST,SIZE)
    prefix,sites,purchase,field_scores = prepare(system,config,FIRST,778011+index,count=SIZE)
    ids = np.arange(SIZE)
    observer = joint_filter(system,config,data)
    hidden = ~data["mask"][:, 1].any(axis=1)
    np.put_along_axis(hidden,sites,False,axis=1)
    plan = data["a"][:, CHOICE:FUTURE]
    future_value,current_value = panel_values(observer,plan,sites,hidden)
    before = cell(prefix.mean(2))
    model_table = np.asarray(table["preview_model"])[before]
    table_priority = np.asarray(table["estimated_values"])[before]
    _, margin = margins(prefix)
    tie_order = np.random.default_rng(778211+index).permutation(SIZE)
    orders = {}
    for name,priority in (("future_cov",future_value),("current_cov",current_value),
                          ("table",table_priority),("margin",-margin)):
        orders[name] = tie_order[np.argsort(-priority[tie_order],kind="stable")[:SIZE//4]]
    orders["uniform"] = np.random.default_rng(778111+index).choice(SIZE,SIZE//4,replace=False)
    table_updated = model_table.copy()
    panel_ids = orders["table"]
    table_updated[panel_ids] = np.asarray(table["completed_model"])[before[panel_ids],cell(purchase(panel_ids))]
    original = observer.forecast(plan)[-1]

    def assimilate(chosen):
        updated = Filter(observer.phys,len(chosen),"joint",**config["joint"])
        updated.x = observer.x[chosen].copy()
        updated.p = observer.p[chosen].copy()
        masks = np.zeros((len(chosen),N),bool)
        np.put_along_axis(masks,sites[chosen],True,axis=1)
        updated.update(np.where(masks,data["noisy"][chosen,CHOICE],0),masks,None)
        return updated.forecast(plan[chosen])[-1]

    union = np.unique(np.concatenate(list(orders.values())))
    updated = original.copy()
    updated[union] = assimilate(union)
    truth = data["x"][:, FUTURE]
    original_mse,updated_mse = later_losses(truth,hidden,np.stack([original,updated],axis=1)).T
    np.testing.assert_allclose(original_mse,field_scores()[:,0],rtol=1e-12,atol=1e-13)
    choices = field_scores()
    losses = dict(joint=original_mse,table_choice=choices[ids,table_updated],
                  table_no_buy=choices[ids,model_table])
    for name, chosen in orders.items():
        loss = original_mse.copy()
        loss[chosen] = updated_mse[chosen]
        losses[name] = loss

    # Summarize paired test outcomes within the frozen physics and gain strata.
    references = ("table_choice","current_cov","table","uniform","joint","margin")
    matrix = np.column_stack([losses["future_cov"]]+[losses[k] for k in references])
    ordered = ids.reshape(2,SIZE//2)
    groups = [half[r::4] for half in ordered for r in range(4)]
    rng = np.random.default_rng(778311+index)
    resampled = np.zeros((10000,matrix.shape[1]))
    for group in groups:
        resampled += matrix[rng.choice(group,(10000,len(group)),replace=True)].sum(axis=1)
    contrasts = {}
    for j,name in enumerate(references,1):
        effect = 1-matrix[:,0].mean()/matrix[:,j].mean()
        low,high = np.quantile(1-resampled[:,0]/resampled[:,j],[.0125,.9875]).tolist()
        contrasts[name] = dict(reduction=float(effect),interval=[low,high],
                               passes=bool(effect>=.05 and low>0))
    unrealized = np.setdiff1d(ids,union)
    updated[unrealized] = assimilate(unrealized)
    census_mse = later_losses(truth,hidden,updated[:,None])[:,0]
    gain = original_mse-census_mse
    best = np.sort(gain[gain>0])[::-1][:SIZE//4].sum()
    summary = dict(mse={k:float(v.mean()) for k,v in losses.items()},contrasts=contrasts,
                   gate=all(contrasts[k]["passes"] for k in ("table_choice","current_cov")),
                   overlap_future_and_current=len(np.intersect1d(orders["future_cov"],orders["current_cov"])),
                   same_purchases_assimilation_vs_choice=float(1-losses["table"].mean()/losses["table_choice"].mean()),
                   hindsight_maximum_reduction=float(best/original_mse.sum()),
                   census_spearman_future=float(spearmanr(future_value,gain).statistic),
                   census_spearman_current=float(spearmanr(current_value,gain).statistic))
    with (RESULTS/f"forecast_assimilation_{system}.csv").open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(["episode","omitted","regime","value_future","value_current","completed_joint_mse"]
                        +list(losses)+[f"paid_{key}" for key in orders])
        masks = [np.isin(ids,order) for order in orders.values()]
        for i in ids:
            writer.writerow([FIRST+i,int(i>=SIZE//2),REGIMES[i%4],future_value[i],current_value[i],census_mse[i]]
                            +[loss[i] for loss in losses.values()]+[int(mask[i]) for mask in masks])
    return summary


def main():
    for manifest in ("forecast_followthrough_assets.json",):
        for path,digest in json.loads((CONFIG/manifest).read_text()).items():
            assert sha256(Path(path).read_bytes()).hexdigest()==digest
    expected,path = (CONFIG/"forecast_assimilation_table.sha256").read_text().split()
    assert sha256(Path(path).read_bytes()).hexdigest()==expected
    tables = json.loads(Path(path).read_text())
    fit = json.loads(Path("configs/selected.json").read_text())
    result = {system:evaluate(system,index,fit[system],tables[system]) for index,system in enumerate(SYSTEMS)}
    (RESULTS/"forecast_assimilation.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
