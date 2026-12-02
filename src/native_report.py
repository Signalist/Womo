"""Encode one byte of late prediction information alongside an unchanged audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats.qmc import Sobol

from joint_decode_data import read_weather, weather_members
from native_delayed import LOCK as DELAYED, calibration, model_pair
from native_triplet import BASIS, FIT, MASKS, OLD, geometry, restricted, sources
from ndbc_deployment import COLUMNS, ROOT, fetch

LOCK = Path("configs/icml/native_report.json")
OUT = Path("results/icml")
TABLE = OUT/"native_report_sites.csv"
MODES = ("audit", "correction4", "direct4", "direction8", "coordinate8", "raw32", "direct64")
AUDIT = np.dtype([("index", "<u4"), ("score", "<f8", (2,))])
REPORT = np.dtype(AUDIT.descr+[("extra", "u1")])
RAW = np.dtype([("index", "<u4"), ("value", "<f4", (6,))])
assert (AUDIT.itemsize, REPORT.itemsize, RAW.itemsize) == (20, 21, 28)


def encode(value, scale, limit):
    steps = 3*np.maximum(scale,2.**-20)/limit
    rounded = np.rint(value/steps)
    code = np.clip(rounded,-limit,limit).astype(np.int8)
    return code, steps, np.abs(rounded)>limit


def pack_pair(code):
    if code.shape[-1]!=2 or np.any(np.abs(code)>7):
        raise ValueError("A report needs two signed four-bit correction codes.")
    return ((code[...,0]+7) | ((code[...,1]+7)<<4)).astype(np.uint8)


def unpack_pair(byte):
    low, high = byte & 15, byte >> 4
    if np.any((low==15) | (high==15)):
        raise ValueError("Reserved correction code.")
    return np.stack([low,high],axis=-1).astype(np.int8)-7


def score_coefficients(features, issued, anchor, moment, pilot):
    early = -(issued[:,:18] @ BASIS)/9
    late = -2*(issued[:,18:] @ BASIS)/9
    offsets = ((issued-anchor[:,:,None])**2)
    a = offsets[:,:18].mean(axis=1) @ BASIS
    b = offsets[:,18:].mean(axis=1) @ BASIS
    prefix,standard,catalog = pilot
    distance=np.sum((features[:,None,:9]/standard-prefix)**2,axis=2)
    chosen=np.argsort(distance,axis=1,kind="stable")[:,:128]
    mean=catalog[chosen].mean(axis=1)
    offset=b+np.einsum("ni,nio->no",mean[:,18:],late)
    probabilities,weights,_=geometry(early,moment[:18,:18])
    jitter=1e-6*np.trace(moment)/len(moment)
    covariance=np.stack([moment[np.ix_(mask,mask)] for mask in MASKS])+jitter*np.eye(6)
    lower=np.linalg.cholesky(covariance)
    coefficient=np.linalg.solve(covariance,(moment[:18,18:] @ late)[:,MASKS])
    return probabilities,weights,coefficient,lower,a,offset,mean[:,:18]


def report_geometry(weights, coefficient, lower):
    metric=lower.transpose(0,2,1)
    u=metric @ weights
    v=metric @ coefficient
    inverse=np.linalg.pinv(u)
    best=inverse @ v
    tail=v-u @ best
    np.testing.assert_allclose(u.transpose(0,1,3,2) @ tail,0,atol=2e-11,rtol=0.)
    return metric,u,v,inverse,best,tail


def choose(prediction, truth, queries):
    scores=prediction @ BASIS.T
    adjusted=scores[:,:,None,:]+queries
    winners=adjusted.argmin(axis=-1)
    true_query=truth[:,None,:]+queries
    attained=np.take_along_axis(true_query[:,None],winners[...,None],axis=3)[...,0]
    return winners, adjusted, attained-true_query.min(axis=2)[:,None]


def certificate(adjusted, winner, step, received):
    contrast=BASIS[None]-BASIS[:,None]
    bound=np.einsum("abi,nsi->nsab",np.abs(contrast),step/2)
    bound=np.take_along_axis(bound[:,:,None],winner[...,None,None],axis=3)[...,0,:]
    chosen=np.take_along_axis(adjusted,winner[...,None],axis=3)
    margin=adjusted-chosen-bound
    alternatives=np.arange(3)!=winner[...,None]
    return ((margin>1e-12) | ~alternatives).all(axis=3) & (np.abs(received)<7).all(axis=2)[:,:,None]


def batch(features, issued, anchor, target, moment, pilot, queries, start):
    law,w,d,lower,a,b,mean=score_coefficients(features,issued,anchor,moment,pilot)
    # A report can only be formed from the measured early values.
    measured=(target[:,:18]-anchor[:,:18])[:,MASKS]
    centered=measured-mean[:,MASKS]
    send=a[:,None]+np.einsum("nsi,nsio->nso",measured,w)
    real_prediction=np.einsum("nsi,nsio->nso",centered,d)
    metric,u,v,inv,base_coef,remainder=report_geometry(w,d,lower)
    sent_correction=np.einsum("nsi,nsio->nso",centered,d-w @ base_coef)
    base=np.einsum("nsi,nsio->nso",centered,w)[:, :, None] @ base_coef
    base=base[:,:,0]
    np.testing.assert_allclose(base+sent_correction,real_prediction,atol=2e-12,rtol=1e-10)
    report_code,step,clipped=encode(sent_correction,np.linalg.norm(remainder,axis=2),7)

    # Encode every hypothetical mask separately with the same public window index.
    index=np.arange(start,start+len(target),dtype=np.uint32)[:,None]
    packet=np.empty(law.shape,dtype=REPORT)
    packet["index"]=index
    packet["score"]=send
    packet["extra"]=pack_pair(report_code)
    blob=packet.tobytes()
    recovered=np.frombuffer(blob,dtype=REPORT).reshape(law.shape)
    plain=np.empty(law.shape,dtype=AUDIT)
    plain["index"]=index
    plain["score"]=send
    shorter=np.frombuffer(plain.tobytes(),dtype=np.uint8).reshape(*law.shape,AUDIT.itemsize)
    longer=np.frombuffer(blob,dtype=np.uint8).reshape(*law.shape,REPORT.itemsize)
    np.testing.assert_array_equal(shorter,longer[...,:AUDIT.itemsize])
    q=unpack_pair(recovered["extra"])
    np.testing.assert_array_equal(q,report_code)
    audit_increment=recovered["score"]-a[:,None]-np.einsum("nsi,nsio->nso",mean[:,MASKS],w)
    reconstructed=(audit_increment[:,:,None] @ base_coef)[:,:,0]
    estimated= reconstructed + q*step

    direct_code,direct_step,direct_clip=encode(real_prediction,np.linalg.norm(v,axis=2),7)
    direct_code=unpack_pair(pack_pair(direct_code))
    direction,spectrum,right=np.linalg.svd(remainder,full_matrices=False)
    whitened=np.linalg.solve(lower,centered[...,None])[...,0]
    along=np.sum(direction[:,:,:,0]*whitened,axis=2)
    u8,dir_step,dir_clip=encode(along,1.,127)
    component=(u8*dir_step*spectrum[:,:,0])[:,:,None]*right[:,:,0]

    # The best individual raw coordinate is chosen in the same whitened pilot
    # metric, and its audit-predictable portion is removed before encoding.
    raw_tail=metric-u @ (inv @ metric)
    raw_power=np.sum(raw_tail**2,axis=2)
    raw_cross=raw_tail.transpose(0,1,3,2) @ remainder
    reduction=np.divide(np.sum(raw_cross**2,axis=-1),raw_power,
                        out=np.zeros_like(raw_power),where=raw_power>1e-20)
    chosen=reduction.argmax(axis=2)
    field=np.take_along_axis(raw_tail,chosen[:,:,None,None],axis=3)[...,0]
    raw_selected=np.sum(field*whitened,axis=2)
    variance=np.take_along_axis(raw_power,chosen[...,None],axis=2)[...,0]
    row=np.take_along_axis(raw_cross,chosen[:,:,None,None],axis=2)[:,:,0]
    raw_code,raw_step,raw_clip=encode(raw_selected,np.sqrt(variance),127)
    response=np.divide(row,variance[...,None],out=np.zeros_like(row),where=variance[...,None]>1e-20)
    r32=np.empty(law.shape,dtype=RAW)
    r32["index"]=index
    r32["value"]=measured
    unpacked32=np.frombuffer(r32.tobytes(),dtype=RAW).reshape(law.shape)
    fp32=np.einsum("nsi,nsio->nso",unpacked32["value"]-mean[:,MASKS],d)
    updates=(reconstructed,estimated,direct_code*direct_step,reconstructed+component,
             reconstructed+(raw_code*raw_step)[...,None]*response,fp32,real_prediction)

    truth=((target[:,18:,None]-issued[:,18:])**2).mean(axis=1)
    direct_win,_,_=choose(b[:,None]+real_prediction,truth,queries)
    results={}
    for mode,update in zip(MODES,updates):
        winner,scores,regret=choose(b[:,None]+update,truth,queries)
        results[f"{mode}_mse"]=float(np.sum(law*np.sum((update-real_prediction)**2,axis=2)))
        results[f"{mode}_regret"]=float(np.sum(law*regret[:,:,1:].mean(axis=2)))
        results[f"{mode}_default_regret"]=float(np.sum(law*regret[:,:,0]))
        results[f"{mode}_agreement"]=float(np.sum(law*np.mean(winner[:,:,1:]==direct_win[:,:,1:],axis=2)))
        if mode=="correction4":
            safe=certificate(scores,winner,step,q)
            assert not np.any(safe & (winner!=direct_win))
            results["certified_cost_share"]=float(np.sum(law*safe[:,:,1:].mean(axis=2)))
            results["certified_default_share"]=float(np.sum(law*safe[:,:,0]))
            results["certified_events"]=int(safe.sum())
    for label, events in (("correction4",clipped.any(axis=2)),("direct4",direct_clip.any(axis=2)),
                          ("direction8",dir_clip),("coordinate8",raw_clip)):
        results[f"{label}_clip"]=float(np.sum(law*events))
    spectrum_power=np.linalg.svd(remainder,compute_uv=False)**2
    results["rank1_omitted_pilot_energy"]=float(np.sum(law*spectrum_power[:,:,1]))
    results["omitted_pilot_energy"]=float(np.sum(law*spectrum_power.sum(axis=2)))
    return results,blob


def query_costs(fit,old):
    separations=[]
    for record in sources(weather_members("pilot")):
        if len(record.features):
            issued=model_pair(record,fit,old,restricted)
            late=((record.future[:,18:,None]-issued[:,18:])**2).mean(axis=1)
            ranked=np.sort(late,axis=1)
            separations.append(ranked[:,1]-ranked[:,0])
    return query_from_gaps(np.concatenate(separations))


def query_from_gaps(gaps):
    half_width=np.median(gaps)
    offsets=(2*Sobol(d=2,scramble=True,seed=51040).random_base2(4)-1)*half_width
    return np.vstack([np.zeros(3),offsets @ BASIS.T]),float(half_width)


def worker(job):
    key,path,fit,old,pilot,queries=job
    with gzip.open(path,"rt",encoding="ascii") as stream:
        fields=stream.readline().split()
    meta=dict(group=key[0],source=f"{key[1]}-{key[2]}",sha256=sha256(path.read_bytes()).hexdigest(),windows=0)
    if not set(COLUMNS).issubset(fields):
        return dict(**meta,exclusion="missing weather column")
    record=read_weather(path,*key)
    n=meta["windows"]=record.metadata["observed"]
    if not n:
        return dict(**meta,exclusion="no complete window")
    issued=model_pair(record,fit,old,restricted)
    anchor=issued[:,:,2]+np.asarray(old["moments"]["center"])
    moment=np.asarray(old["moments"]["covariance"])
    return score_run(meta,record.features,issued,anchor,record.future,moment,pilot,queries)


def score_run(meta,features,issued,anchor,target,moment,pilot,queries):
    n=len(target)
    digest=sha256()
    sums={}
    for start in range(0,n,32):
        part=slice(start,start+32)
        outcome,frames=batch(features[part],issued[part],anchor[part],
                             target[part],moment,pilot,queries,start)
        digest.update(frames)
        sums={k:sums.get(k,0.)+value for k,value in outcome.items()}
    meta.update(dict(exclusion="",packet_sha256=digest.hexdigest(),
                     encoded_possible_frames=n*len(MASKS),encoded_possible_bytes=n*len(MASKS)*REPORT.itemsize))
    return dict(**meta,**{k:int(v) if k=="certified_events" else v/n for k,v in sums.items()})


def summarize(rows, half_width, physical=False):
    valid=[row for row in rows if int(row["windows"])]
    groups=sorted({row["group"] for row in valid})
    excluded={"group","source","sha256","windows","exclusion","packet_sha256","encoded_possible_frames",
              "encoded_possible_bytes","certified_events","board"}
    keys=[key for key in valid[0] if key not in excluded]
    def means(selected):
        return np.mean([[float(row[k]) for k in keys] for row in selected],axis=0)

    if physical:
        pooled=[]
        for group in groups:
            by_board=[means([r for r in valid if r["group"]==group and int(r["board"])==board])
                      for board in (3,4,5)]
            pooled.append(np.mean(by_board,axis=0))
        pooled=np.stack(pooled)
    else:
        pooled=np.stack([means([r for r in valid if r["group"]==g]) for g in groups])
    size_gate=len(groups)==40 if physical else len(groups)>=6
    mean=pooled.mean(axis=0)
    pooled_metrics=dict(zip(keys,mean.tolist()))
    rng=np.random.default_rng(384320)
    draws=pooled[rng.integers(len(groups),size=(50000,len(groups)))].mean(axis=1)

    def compare(a,b):
        i,j=keys.index(a),keys.index(b)
        return dict(ratio=float(mean[i]/mean[j]),
                    interval=np.quantile(draws[:,i]/draws[:,j],[.025,.975]).tolist(),
                    groups_improved=int((pooled[:,i]<pooled[:,j]).sum()))

    comparison={mode:compare("correction4_mse",f"{mode}_mse")
                for mode in ("direct4","direction8","coordinate8")}
    equivalent=compare("correction4_regret","direct64_regret")
    payload={
        "scheduled":len(rows),"eligible":len(valid),"regions":len(groups),
        "windows":sum(int(r["windows"]) for r in valid),"query_count":16,
        "pilot_query_half_width":half_width,"metrics":pooled_metrics,
        "correction_to_equal_byte_score_mse":comparison,
        "correction_to_direct64_query_regret":equivalent,
        "correction_to_audit_query_regret":compare("correction4_regret","audit_regret"),
        "primary_criterion_met":bool(size_gate and all(row["interval"][1]<1 for row in comparison.values())),
        "regret_equivalent_to_raw_direct":bool(size_gate and
                                              equivalent["interval"][0]>=.98 and equivalent["interval"][1]<=1.02),
        "audit_byte_identical_possible_frames":sum(int(r["encoded_possible_frames"]) for r in valid),
        "encoded_possible_report_bytes":sum(int(r["encoded_possible_bytes"]) for r in valid),
        "certified_mask_query_events":sum(int(r["certified_events"]) for r in valid),
        "verified_certificate_violations":0,
        "bytes_per_audit":AUDIT.itemsize,"bytes_per_augmented_audit":REPORT.itemsize,
        "bytes_per_raw_float32":RAW.itemsize,"bytes_per_raw_float64":52,
        "exclusions":{r["source"]:r["exclusion"] for r in rows if not int(r["windows"])},
    }
    if physical:
        payload["conditions"]=payload.pop("regions")
        payload["tested_boards"]=[3,4,5]
    text=json.dumps(payload,indent=2,allow_nan=False)+"\n"
    output="native_report_physical.json" if physical else "native_report.json"
    (OUT/output).write_text(text)
    print(text,end="",flush=True)


def test():
    lock=json.loads(LOCK.read_text())
    for file in (FIT,OLD,DELAYED):
        assert sha256(file.read_bytes()).hexdigest()==lock["parent_locks"][file.name]
    fit,old=[json.loads(file.read_text()) for file in (FIT,OLD)]
    pilot=calibration(fit,old)
    queries,half_width=query_costs(fit,old)
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        files=list(pool.map(fetch,lock["members"]))
    jobs=[(key,path,fit,old,pilot,queries) for key,path in zip(lock["members"],files,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(worker,jobs))
    with TABLE.open("w",newline="") as stream:
        keys=list(dict.fromkeys(key for row in rows for key in row))
        writer=csv.DictWriter(stream,keys,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,half_width)


def controls():
    codes=np.stack(np.meshgrid(np.arange(-7,8),np.arange(-7,8)),axis=-1).reshape(-1,2)
    np.testing.assert_array_equal(unpack_pair(pack_pair(codes)),codes)
    bad_rejected=0
    for value in range(256):
        if (value & 15)==15 or (value >> 4)==15:
            try:
                unpack_pair(np.uint8(value))
            except ValueError:
                bad_rejected+=1
    assert bad_rejected==31
    # Same nominal winner but a legal later cost separates two score vectors.
    vectors=np.array([[0.,1.,4.],[0.,2.,4.]])
    cost=np.array([0.,-1.5,0.])
    np.testing.assert_array_equal(vectors.argmin(axis=1),[0,0])
    np.testing.assert_array_equal((vectors+cost).argmin(axis=1),[1,0])
    from itertools import product

    rng=np.random.default_rng(90824)
    relative=rng.normal(size=(64,1,4,2))
    adjusted=relative @ BASIS.T
    width=rng.uniform(.01,1.,size=(64,1,2))
    winners=adjusted.argmin(axis=3)
    certified=certificate(adjusted,winners,width,np.zeros((64,1,2),dtype=np.int8))
    corner_winners=[]
    for sign in product((-1,1),repeat=2):
        err=width*np.array(sign)/2
        corner_winners.append((adjusted+(err @ BASIS.T)[:,:,None]).argmin(axis=3))
    exhaustive=np.all(np.asarray(corner_winners)==winners,axis=0)
    np.testing.assert_array_equal(certified,exhaustive)
    endpoint=certificate(adjusted,winners,width,np.full((64,1,2),7,dtype=np.int8))
    assert not endpoint.any()
    payload={"valid_code_pairs":len(codes),"rejected_reserved_bytes":bad_rejected,
             "exact_margin_cell_corner_checks":int(winners.size),
             "equal_nominal_winner_different_later_query":True,"score_field_offset":4,
             "packet_sizes":[16,20,21,28,52]}
    text=json.dumps(payload,indent=2,allow_nan=False)+"\n"
    (OUT/"native_report_controls.json").write_text(text)
    print(text,end="")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("test","stats","controls"))
    args=parser.parse_args()
    if args.stage=="test":
        test()
    elif args.stage=="stats":
        prior=json.loads((OUT/"native_report.json").read_text())
        with TABLE.open() as stream:
            summarize(list(csv.DictReader(stream)),prior["pilot_query_half_width"])
    else:
        controls()
