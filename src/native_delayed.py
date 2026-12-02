"""Optimize a six-read audit for choosing a forecast for the later target."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from joint_decode_data import read_weather, weather_members
from native_exchange_weather import LOCK as MAPPING, model_pair
from native_triplet import BASIS, FIT, FULL_A, MASKS, OLD, design_cost, geometry, regret, restricted, sources
from ndbc_deployment import COLUMNS, ROOT, fetch

LOCK = Path("configs/icml/native_delayed.json")
OUT = Path("results/icml")
TABLE = OUT/"native_delayed_sites.csv"
SUMMARY = OUT/"native_delayed.json"
LAWS = ("product", "current", "later_direct", "later_audit")
SELECTORS = ("direct", "audit")


def loss_of_compression(weights, direct, lower):
    """Prediction energy orthogonal to the audited score span in the pilot metric."""
    u = lower.transpose(0, 2, 1) @ weights
    v = lower.transpose(0, 2, 1) @ direct
    remainder = v-u @ (np.linalg.pinv(u) @ v)
    return np.sum(remainder**2, axis=(-2, -1)), np.sum(v**2, axis=(-2, -1))


def calibration(fit, old):
    records = sources(weather_members("pilot"))
    assert [r.metadata for r in records] == old["pilot"]
    features, residuals = [], []
    for r in records:
        if len(r.features):
            issued = model_pair(r, fit, old, restricted)
            features.append(r.features[:, :9])
            residuals.append(r.future-issued[:, :, 2]-np.asarray(old["moments"]["center"]))
    prefix = np.concatenate(features)
    scale = prefix.std(axis=0)
    return prefix/scale, scale, np.concatenate(residuals)


def selectors(early, anchor, weights, coefficient, mean, late_offset, mapping):
    """Apply both later rules to just the six values in each candidate mask."""
    audit_score = anchor[:, None] + np.einsum("nsi,nsio->nso", early[:, MASKS], weights)
    from_audit = late_offset[:, None] + mapping[0] + audit_score @ mapping[1:]
    from_reads = late_offset[:, None] + np.einsum("nsi,nsio->nso", (early-mean)[:, MASKS], coefficient)
    return audit_score, from_reads, from_audit


def plan(features, issued, anchors, moment, pilot, mapping):
    early = -2*(issued[:, :18] @ BASIS)/18
    late = -2*(issued[:, 18:] @ BASIS)/9
    offsets = (issued-anchors[:, :, None])**2
    a0 = offsets[:, :18].mean(axis=1) @ BASIS
    b0 = offsets[:, 18:].mean(axis=1) @ BASIS
    px, scale, catalog = pilot
    distance = np.sum((features[:, None, :9]/scale-px)**2, axis=2)
    choice = np.argsort(distance, axis=1, kind="stable")[:, :128]
    draws = catalog[choice]
    mean = draws.mean(axis=1)
    b1 = b0 + np.einsum("ni,nio->no", mean[:, 18:], late)
    p, weights, _ = geometry(early, moment[:18, :18])
    regularizer = 1e-6*np.trace(moment)/len(moment)
    blocks = np.stack([moment[np.ix_(ids, ids)] for ids in MASKS]) + regularizer*np.eye(6)
    transport = moment[:18, 18:] @ late
    coefficient = np.linalg.solve(blocks, transport[:, MASKS])
    full_coefficient = np.linalg.solve(moment[:18, :18]+regularizer*np.eye(18), transport)
    held_early = draws[:, :, :18]
    expected_early = (a0[:, None]+np.einsum("nki,nio->nko", held_early, early)) @ BASIS.T
    expected_late = (b0[:, None]+np.einsum("nki,nio->nko", draws[:, :, 18:], late)) @ BASIS.T
    audit = a0[:, None, None] + np.einsum("nksi,nsio->nkso", held_early[:, :, MASKS], weights)
    later_audit = b0[:, None, None] + mapping[0] + audit @ mapping[1:]
    later_direct = b1[:, None, None] + np.einsum(
        "nksi,nsio->nkso", (held_early-mean[:, None, :18])[:, :, MASKS], coefficient
    )
    costs = np.stack([regret(candidate, expected)[0].mean(axis=1) for candidate, expected in
                      ((audit, expected_early), (later_direct, expected_late), (later_audit, expected_late))])
    solved = [[design_cost(x, q) for x,q in zip(c, p)] for c in costs]
    laws = np.stack([p]+[np.stack([entry[0] for entry in section]) for section in solved])
    max_gap = max(entry[1] for section in solved for entry in section)
    return a0, b0, b1, weights, coefficient, full_coefficient, mean[:, :18], laws, blocks, max_gap


def score_batch(features, issued, anchors, target, moment, pilot, mapping):
    a0,b0,b1,weights,coefficient,full_coef,mean,laws,blocks,gap = plan(
        features, issued, anchors, moment, pilot, mapping
    )
    # The three optimized acquisition laws have been sealed before touching the target.
    r = target[:, :18]-anchors[:, :18]
    early_mse = (target[:, :18, None]-issued[:, :18])**2
    true_early = early_mse.mean(axis=1)
    true_later = ((target[:, 18:, None]-issued[:, 18:])**2).mean(axis=1)
    audit_score, direct, audit = selectors(r,a0,weights,coefficient,mean,b1,mapping)
    # The audit selector uses b0 and the previously fitted intercept, not the nearest-neighbor mean.
    audit += (b0-b1)[:, None]
    conditional_full = b1 + np.einsum("ni,nio->no", r-mean, full_coef)
    p = laws[0]
    reports = {}
    for name, full_pred in zip(SELECTORS,(direct, audit)):
        regret_table, _ = regret(full_pred,true_later)
        for key, value in zip(LAWS,np.einsum("kns,ns->k",laws,regret_table)):
            reports[f"{name}_{key}"] = float(value)
        oracle = np.stack([design_cost(loss,ref)[0] for loss,ref in zip(regret_table,p)])
        reports[f"{name}_oracle"] = float((oracle*regret_table).sum())
    reports["direct_prefix"] = float(regret(b1[:, None],true_later)[0].sum())
    reports["direct_full"] = float(regret(conditional_full[:, None],true_later)[0].sum())
    reports["optimal_future_loss"] = float(true_later.min(axis=1).sum())
    audit_r = regret(audit_score,true_early)[0]
    for key, value in zip(LAWS,np.einsum("kns,ns->k",laws,audit_r)):
        reports[f"current_{key}"] = float(value)

    exact = true_early @ BASIS
    weighted = np.einsum("kns,nso->kno", laws, audit_score)
    np.testing.assert_allclose(weighted, np.broadcast_to(exact, weighted.shape), atol=1e-11, rtol=1e-10)
    change = laws[1:]-p
    errors = audit_score-exact[:, None]
    conditional_covariance = np.einsum("kns,nso,nsp->knop", change, errors,errors)
    conditional_noise = np.einsum("kns,nsio,nsio->kn",change,weights,weights)
    moment_diffs = {
        "max_pair":float(np.max(np.abs(change@FULL_A.T))),
        "max_audit_covariance":float(np.max(np.abs(conditional_covariance))),
        "max_white_noise":float(np.max(np.abs(conditional_noise))),
        "max_lp_gap":float(gap),
    }
    for key in ("max_pair","max_audit_covariance","max_white_noise"):
        np.testing.assert_array_less(moment_diffs[key], 1e-10)
    left, total = loss_of_compression(weights, coefficient, np.linalg.cholesky(blocks))
    reports["unreported_prediction_energy"] = float(np.sum(p*left))
    reports["direct_prediction_energy"] = float(np.sum(p*total))
    return reports, moment_diffs


def worker(job):
    key,path,fit,old,pilot,mapping = job
    with gzip.open(path,"rt",encoding="ascii") as stream:
        schema=stream.readline().split()
    if not set(COLUMNS).issubset(schema):
        return dict(group=key[0],source=f"{key[1]}-{key[2]}",windows=0,
                    sha256=sha256(path.read_bytes()).hexdigest(),exclusion="missing column")
    record=read_weather(path,*key)
    meta=record.metadata
    n=meta["observed"]
    out=dict(group=key[0],source=meta["source"],windows=n,sha256=meta["sha256"],
             exclusion="" if n else "no complete window")
    if not n:
        return out
    issued=model_pair(record,fit,old,restricted)
    anchors=issued[:,:,2]+np.asarray(old["moments"]["center"])
    moment=np.asarray(old["moments"]["covariance"])
    sums,peaks={},{}
    for start in range(0,n,24):
        part=slice(start,start+24)
        stats,checks=score_batch(record.features[part],issued[part],anchors[part],record.future[part],
                                 moment,pilot,mapping)
        sums={k:sums.get(k,0)+v for k,v in stats.items()}
        peaks={k:max(peaks.get(k,0),v) for k,v in checks.items()}
    out.update({k:v/n for k,v in sums.items()},**peaks)
    return out


def summarize(rows):
    valid=[r for r in rows if int(r["windows"])]
    groups=sorted({r["group"] for r in valid})
    keys=[k for k in valid[0] if k.startswith(("direct_","audit_","current_","optimal_","unreported_"))]
    pooled=np.stack([np.mean([[float(r[k]) for k in keys] for r in valid if r["group"]==g],axis=0)
                     for g in groups])
    total=dict(zip(keys,pooled.mean(axis=0).tolist()))
    rng=np.random.default_rng(551104)
    draws=pooled[rng.integers(len(groups),size=(50000,len(groups)))].mean(axis=1)

    def compare(which, against):
        candidate,baseline=keys.index(which),keys.index(against)
        ci=np.quantile(draws[:,candidate]/draws[:,baseline],[.025,.975])
        return dict(ratio=total[which]/total[against],interval=ci.tolist(),
                    groups_improved=int((pooled[:,candidate]<pooled[:,baseline]).sum()))

    result = {
        "scheduled_station_years":len(rows),"eligible_station_years":len(valid),"regions":len(groups),
        "windows":sum(int(row["windows"]) for row in valid),
        "means":total,
        "direct_primary_to_product":compare("direct_later_direct","direct_product"),
        "direct_primary_to_current":compare("direct_later_direct","direct_current"),
        "audit_later_to_product":compare("audit_later_audit","audit_product"),
        "direct_later_actual_loss_to_product":(
            (total["optimal_future_loss"]+total["direct_later_direct"])/
            (total["optimal_future_loss"]+total["direct_product"])),
        "unreported_share_of_calibrated_prediction_energy":
            total["unreported_prediction_energy"]/total["direct_prediction_energy"],
        "exclusions":{row["source"]:row["exclusion"] for row in rows if not int(row["windows"])},
        "checks":{key:max(float(row[key]) for row in valid) for key in valid[0] if key.startswith("max_")},
    }
    result["primary_criterion_met"] = bool(
        len(groups)>=6 and all(result[k]["ratio"]<=.99 and result[k]["interval"][-1]<1
                              for k in ("direct_primary_to_product","direct_primary_to_current")))
    payload=json.dumps(result,indent=2,allow_nan=False)+"\n"
    SUMMARY.write_text(payload)
    print(payload,end="",flush=True)


def test():
    seal=json.loads(LOCK.read_text())
    for base in (FIT, OLD, MAPPING):
        if sha256(base.read_bytes()).hexdigest()!=seal["parent_locks"][base.name]:
            raise ValueError(f"Prior inputs changed for {base.name}.")
    fit,old=[json.loads(p.read_text()) for p in (FIT,OLD)]
    mapping=np.asarray(json.loads(MAPPING.read_text())["later_mapping"])
    pilot=calibration(fit,old)
    keys=seal["members"]
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths=list(pool.map(fetch,keys))
    jobs=[(key,path,fit,old,pilot,mapping) for key,path in zip(keys,paths,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(worker,jobs))
    with TABLE.open("w",newline="") as stream:
        fields=list(dict.fromkeys(key for row in rows for key in row))
        write=csv.DictWriter(stream,fields,lineterminator="\n")
        write.writeheader()
        write.writerows(rows)
    summarize(rows)


def controls():
    w=np.eye(6)[None,:,:2]
    exact_model=w @ np.array([[2.,3.],[4.,0.]])
    hidden=exact_model.copy()
    hidden[0,2,0]=5.
    lower=np.eye(6)[None]
    loss1,energy1=loss_of_compression(w,exact_model,lower)
    loss2,energy2=loss_of_compression(w,hidden,lower)
    np.testing.assert_allclose(loss1,0.,atol=1e-14)
    np.testing.assert_allclose(loss2,[25.])
    # Two early readings with the same two audit contrasts can give different later predictions.
    opposite=np.zeros((2,6))
    opposite[:,2]=[1.,-1.]
    np.testing.assert_array_equal(opposite @ w[0],np.zeros((2,2)))
    np.testing.assert_array_equal(opposite @ hidden[0],[[5.,0.],[-5.,0.]])
    invisible = np.zeros(6)
    invisible[2] = -1.
    derivative = invisible @ hidden[0,:,0]
    reversal_radius = -2./derivative
    np.testing.assert_allclose(reversal_radius,.4)
    assert 2. + (reversal_radius-.001)*derivative > 0
    assert 2. + (reversal_radius+.001)*derivative < 0
    result={"sufficient_prediction_total_energy":float(energy1[0]),
            "sufficient_prediction_omitted_energy":float(loss1[0]),
            "insufficient_prediction_total_energy":float(energy2[0]),
            "insufficient_prediction_omitted_energy":float(loss2[0]),
            "exact_binary_gap_reversal_radius":float(reversal_radius)}
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    (OUT/"native_delayed_controls.json").write_text(text)
    print(text,end="")


def verify_sources():
    """Check two held-out archives with a separate raw parser and scoring path."""
    from joint_decode_replay import parse_weather
    from native_menu_replay import predict

    fit,old=[json.loads(p.read_text()) for p in (FIT,OLD)]
    mapping=np.asarray(json.loads(MAPPING.read_text())["later_mapping"])
    covariance=np.asarray(old["moments"]["covariance"])
    pilot=calibration(fit,old)
    calibration_offset=np.asarray(old["moments"]["center"])
    with TABLE.open() as stream:
        benchmark={row["source"]:row for row in csv.DictReader(stream)}
    results=[]
    for source in ("44007-2025","41001-2025"):
        site,year=source.split("-")
        path=ROOT/f"{site}h{year}.txt.gz"
        x,p,y,_=parse_weather(path,int(year))
        row=benchmark[source]
        assert len(x)==int(row["windows"]) and sha256(path.read_bytes()).hexdigest()==row["sha256"]
        f=predict(x,p,old["model"])
        g=predict(x[:,[0,1,2,9,10,11,12]],p,fit["reduced_model"])
        issued=np.stack([p,g,f],axis=2)
        anchor=f+calibration_offset
        sums={f"{selector}_{law}":0. for selector in SELECTORS for law in LAWS}
        for start in range(0,len(x),24):
            part=slice(start,start+24)
            current_issued, ref, actual=issued[part],anchor[part],y[part]
            al,bo,bm,_,coef,_,mean,laws,_,_=plan(x[part],current_issued,ref,covariance,pilot,mapping)
            d=-current_issued[:,:18] @ BASIS/9.
            _,_,probabilities=geometry(d,covariance[:18,:18])
            future_loss=((actual[:,18:,None]-current_issued[:,18:])**2).mean(axis=1)
            for j,mask in enumerate(MASKS):
                known=current_issued[:,mask]
                anchor_part=ref[:,mask,None]
                delta=((actual[:,mask,None]-known)**2-(anchor_part-known)**2)/probabilities[:,j,:,None]
                measured_early=al+delta.sum(axis=1) @ BASIS/18.
                audit=bo+mapping[0]+measured_early @ mapping[1:]
                predicted=bm+(np.einsum("ni,nio->no",actual[:,mask]-ref[:,mask]-mean[:,mask],coef[:,j]))
                for label,prediction in zip(SELECTORS,(predicted,audit)):
                    idx=np.argmin(prediction @ BASIS.T,axis=1)
                    cost=future_loss[np.arange(len(idx)),idx]-future_loss.min(axis=1)
                    for name,val in zip(LAWS,laws[:,:,j] @ cost):
                        sums[f"{label}_{name}"]+=float(val)
        gap=max(abs(sums[name]/len(x)-float(row[name])) for name in sums)
        np.testing.assert_array_less(gap,4e-11)
        results.append({"source":source,"windows":len(x),"max_regret_discrepancy":float(gap)})
    text=json.dumps(results,indent=2,allow_nan=False)+"\n"
    (OUT/"native_delayed_replay.json").write_text(text)
    print(text,end="")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("test","stats","controls","verify"))
    args=parser.parse_args()
    if args.mode=="test":
        test()
    elif args.mode=="stats":
        with TABLE.open() as stream:
            summarize(list(csv.DictReader(stream)))
    elif args.mode=="verify":
        verify_sources()
    else:
        controls()
