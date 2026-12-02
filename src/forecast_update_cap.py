"""Compare calibrated forecast-space clipping with identical bought panels."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from forecast_assimilation import joint_filter, panel_values
from forecast_followthrough import CHOICE, CONFIG, FUTURE, RESULTS, cohort, later_losses
from observer import Filter
from world import N, REGIMES, SIGMA, SYSTEMS

CAPS = ("forecast_cap","innovation_cap","state_cap")


def prepare(system, config, start, count, seed, *, layout=1, horizon=FUTURE):
    data = cohort(system,start,count)
    observer = joint_filter(system,config,data,layout)
    hidden = ~data["mask"][:,layout].any(1)
    rng = np.random.default_rng(seed)
    sites = np.stack([rng.choice(np.flatnonzero(row),4,replace=False) for row in hidden])
    np.put_along_axis(hidden,sites,False,axis=1)
    plan = data["a"][:,CHOICE:horizon]
    score,_ = panel_values(observer,plan,sites,hidden)
    ids = np.argsort(-score,kind="stable")[:count//4]
    baseline = observer.forecast(plan)[-1]

    # Read the additional panel only after committing the shared allocation.
    update = Filter(observer.phys,len(ids),"joint",**config["joint"])
    update.x = observer.x[ids].copy()
    update.p = observer.p[ids].copy()
    positions = sites[ids]
    read = np.take_along_axis(data["noisy"][ids,CHOICE],positions,axis=1)
    innovation = read-np.take_along_axis(update.x,positions,axis=1)
    innovation_covariance = update.p[np.arange(len(ids))[:,None,None],
                                    positions[:,:,None],positions[:,None,:]] + SIGMA**2*np.eye(4)
    whitened = np.sqrt((innovation*np.linalg.solve(innovation_covariance,
                                                   innovation[...,None])[...,0]).sum(1))
    masks = np.zeros((len(ids),N),bool)
    added = np.zeros((len(ids),N),float)
    np.put_along_axis(masks,positions,True,axis=1)
    np.put_along_axis(added,positions,read,axis=1)
    update.update(added,masks,None)
    post = update.forecast(plan[ids])[-1]
    diff = post-baseline[ids]
    state_diff = (update.x[:,:-1]-observer.x[ids,:-1]).reshape(diff.shape)
    norms = {CAPS[0]:np.sqrt(later_losses(diff,hidden[ids],np.zeros_like(diff)[:,None])[:,0]),
             CAPS[1]:whitened,
             CAPS[2]:np.sqrt(later_losses(state_diff,hidden[ids],np.zeros_like(state_diff)[:,None])[:,0])}

    def losses():
        truth = data["x"][:,horizon]
        base = later_losses(truth,hidden,baseline[:,None])[:,0]
        full = later_losses(truth[ids],hidden[ids],post[:,None])[:,0]
        return base, full

    return ids,score,norms,losses


def weights(cap,norm):
    if cap==0:
        return np.zeros_like(norm)
    return np.minimum(1,np.divide(cap,norm,out=np.ones_like(norm),where=norm>0))


def quadratic(base,linear,squared,weight):
    return base-weight*linear+weight**2*squared


def calibrate(system, config, index):
    ids,_,norms,generate_losses = prepare(system,config,3730000,1024,884011+index)
    base,updated = generate_losses()
    base = base[ids]
    sq = norms[CAPS[0]]**2
    linear = base-updated+sq
    constant = float(np.clip(linear.sum()/(2*sq.sum()),0,1)) if sq.sum()>0 else 0.
    parameters = dict(constant=constant)
    search = np.r_[np.arange(.1,1.,.1),.95,.975,1.]
    for name,norm in norms.items():
        options = np.r_[0,np.quantile(norm,search),np.inf]
        risks = [quadratic(base,linear,sq,weights(cap,norm)).mean() for cap in options]
        selected = options[np.argmin(risks)]
        parameters[name] = float(selected) if np.isfinite(selected) else None
    return parameters


def evaluate(system, config, index, parameters, *, transfer):
    start = 3750000 if transfer else 3740000
    layout, horizon = (0,35) if transfer else (1,FUTURE)
    ids,priority,norms,generate_losses = prepare(
        system,config,start,2048,884021+100*transfer+index,layout=layout,horizon=horizon
    )
    purchase_weights = {"full":np.ones(len(ids)),"constant":np.full(len(ids),parameters["constant"])}
    for name,norm in norms.items():
        cap = parameters[name]
        purchase_weights[name] = weights(np.inf if cap is None else cap,norm)
    base,updated = generate_losses()
    sq = norms[CAPS[0]]**2
    linear = base[ids]-updated+sq
    losses = {"none":base}
    for name,w in purchase_weights.items():
        losses[name] = base.copy()
        losses[name][ids] = quadratic(base[ids],linear,sq,w)
    np.testing.assert_allclose(losses["full"][ids],updated,rtol=1e-12,atol=1e-14)

    n = len(base)
    names = tuple(losses)
    matrix = np.column_stack(list(losses.values()))
    groups = [half[r::4] for half in np.arange(n).reshape(2,n//2) for r in range(4)]
    rng = np.random.default_rng(884311+100*transfer+index)
    sums = np.zeros((20000,len(names)))
    for group in groups:
        draws = rng.choice(group,(len(sums),len(group)),replace=True)
        sums += matrix[draws].sum(axis=1)
    chosen = names.index("forecast_cap")
    contrasts = {}
    for k,name in enumerate(names):
        if k==chosen:
            continue
        interval = np.quantile(1-sums[:,chosen]/sums[:,k],[.0125,.9875])
        contrasts[name] = dict(reduction=float(1-matrix[:,chosen].mean()/matrix[:,k].mean()),
                               interval=interval.tolist())
    if system=="burgers":
        full = contrasts["full"]
        constant = contrasts["constant"]
        passes = full["reduction"]>=.05 and full["interval"][0]>0
        if not transfer:
            passes = passes and constant["reduction"]>=.02 and constant["interval"][0]>0
    else:
        passes = contrasts["full"]["interval"][0]>-.02
    scale_cols = {k:np.zeros(n) for k in CAPS}
    weight_cols = {k:np.zeros(n) for k in purchase_weights}
    lsq = np.zeros(n)
    llin = np.zeros(n)
    lsq[ids],llin[ids] = sq,linear
    for k in scale_cols:
        scale_cols[k][ids] = norms[k]
    for k in weight_cols:
        weight_cols[k][ids] = purchase_weights[k]
    paid = np.isin(np.arange(n),ids)
    name = "forecast_cap_transfer" if transfer else "forecast_update_cap"
    with (RESULTS/f"{name}_{system}.csv").open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(["episode","omitted","regime","priority","paid","squared","linear"]
                        +[f"norm_{k}" for k in scale_cols]+[f"weight_{k}" for k in weight_cols]
                        +list(losses))
        for i in range(n):
            writer.writerow([start+i,int(i>=n//2),REGIMES[i%4],priority[i],int(paid[i]),lsq[i],llin[i]]
                            +[v[i] for v in scale_cols.values()]+[v[i] for v in weight_cols.values()]
                            +[v[i] for v in losses.values()])
    return dict(parameters=parameters,mse={k:float(v.mean()) for k,v in losses.items()},
                mean_weight={k:float(v.mean()) for k,v in purchase_weights.items()},
                contrasts=contrasts,passes=bool(passes),
                strata=[dict(omitted=bool(group[0]>=n//2),regime=REGIMES[group[0]%4],
                             mse={k:float(v[group].mean()) for k,v in losses.items()})
                        for group in groups])


def main(transfer=False):
    assets = json.loads((CONFIG/"forecast_followthrough_assets.json").read_text())
    for name,digest in assets.items():
        if name.endswith(("_fit.npz","selected.json")):
            assert sha256(Path(name).read_bytes()).hexdigest()==digest
    config = json.loads(Path("configs/selected.json").read_text())
    frozen = None
    if transfer:
        expected, path = (CONFIG/"forecast_cap_transfer.sha256").read_text().split()
        assert sha256(Path(path).read_bytes()).hexdigest()==expected
        frozen = json.loads(Path(path).read_text())
    result = {}
    for i,s in enumerate(SYSTEMS):
        parameters = frozen[s]["parameters"] if transfer else calibrate(s,config[s],i)
        result[s] = evaluate(s,config[s],i,parameters,transfer=transfer)
    name = "forecast_cap_transfer" if transfer else "forecast_update_cap"
    (RESULTS/f"{name}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--transfer",action="store_true")
    main(parser.parse_args().transfer)
