"""Replay count and bitmap metadata under incomplete native verification targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from native_air import COLS, DATES, FIT as FORECAST, PILOT, TEST, examples, get_archive, limited, sha, station_bytes
from native_exchange_weather import model_pair, verify_allocation
from native_menu import embedding, error_matrix, probabilities
from native_menu_weather import BASIS, MASKS


PROTOCOL=Path("configs/icml/native_availability.md")
SEAL=PROTOCOL.with_suffix(".json")
FIT=PROTOCOL.with_name("native_availability_fit.json")
OUT=Path("results/icml")
TABLE=OUT/"native_availability_batches.csv"
CENSUS=OUT/"native_availability_sites.csv"
FORMAT=("independent_bitmap","certified_bitmap","count","plugin")


def signature():
    code = ("native_availability","native_air","native_menu","native_exchange_weather","native_exchange")
    paths = (PROTOCOL,FORECAST,*(Path("src")/f"{m}.py" for m in code))
    return {str(p):sha(p.read_bytes()) for p in paths}


def seal():
    with SEAL.open("x") as file:
        json.dump({"signature":signature(),"test":TEST},file,indent=2)
        file.write("\n")


def check():
    assert json.loads(SEAL.read_text())=={"signature":signature(),"test":list(TEST)}


def prefix_windows(raw,phase,lock):
    stamp=["year","month","day","hour"]
    frame=pd.read_csv(BytesIO(raw),usecols=stamp+list(COLS))
    frame.index=pd.to_datetime(frame[stamp])
    assert not frame.index.has_duplicates
    timeline=pd.date_range(*DATES[phase],freq="h",inclusive="left")
    blocks=frame.reindex(timeline)[list(COLS)].to_numpy(dtype=float).reshape(-1,12,6)
    good=np.isfinite(blocks)&(blocks>=0)
    prefix=good[:,:6].all(axis=(1,2))
    clock=timeline[::12][prefix]
    blocks=blocks[prefix]
    # Preserve target flags for decoding. The forecast uses only the prefix.
    eligible_audit=good[prefix,6:9]
    available=np.concatenate((eligible_audit[:,:,:3].reshape(-1,9),
                              eligible_audit[:,:,3:].reshape(-1,9)),axis=1)
    record=examples(blocks,clock,np.asarray(lock["center"]),np.asarray(lock["scale"]))
    return record,clock,available,int(prefix.sum()),len(prefix)


def fit():
    check()
    raw=get_archive()
    old=json.loads(FORECAST.read_text())
    assert sha(raw)==old["archive_sha256"]
    banks=station_bytes(raw)
    rates=[]
    rows=[]
    for name in PILOT:
        assert sha(banks[name])==old["member_sha256"][name]
        _,_,available,num,scheduled=prefix_windows(banks[name],1,old)
        rates.append(available.mean(axis=0))
        rows.append({"site":name,"prefix_eligible":num,"scheduled":scheduled})
    locked={"signature":signature(),"archive_sha256":old["archive_sha256"],
            "rates":np.mean(rates,axis=0).tolist(),"pilot":rows}
    with FIT.open("x") as stream:
        json.dump(locked,stream,indent=2,allow_nan=False)
        stream.write("\n")


def decode(dense, forecasts, availability, lock, natural):
    covariance=np.asarray(lock["full"]["moments"]["covariance"])[:18,:18]
    anchor=forecasts[:,:,2]+lock["full"]["moments"]["center"][:18]
    D=-forecasts@BASIS/9
    initial=probabilities(D,covariance)
    weights,(initial,_,selected),diag=verify_allocation(D,initial,covariance)
    incidence=np.zeros((9,18))
    for j,mask in enumerate(MASKS):
        incidence[j,mask]=1.
    inclusion=initial@incidence
    count=availability.sum(axis=1)
    scale=18/count
    safe=np.where(availability,dense,anchor)
    clean=(safe[:,:,None]-forecasts)**2@BASIS
    offsets=(anchor[:,:,None]-forecasts)**2@BASIS
    target=(availability[:,:,None]*clean).sum(axis=1)/count[:,None]
    center=(availability[:,:,None]*offsets).sum(axis=1)/count[:,None]
    residual=np.where(availability,dense-anchor,0.)
    bitmap=center[:,None]+scale[:,None,None]*np.einsum("njio,nji->njo",weights,residual[:,MASKS])

    predicted=offsets*np.asarray(natural["rates"])[None,:,None]
    adjusted=availability[:,:,None]*clean-predicted
    cells=predicted.sum(axis=1)[:,None]+np.sum(adjusted[:,MASKS]/inclusion[:,MASKS,None],axis=2)
    count_score=cells/count[:,None,None]
    estimated_count=np.sum(availability[:,MASKS]/inclusion[:,MASKS],axis=2)
    fallback=offsets.mean(axis=1)[:,None,:]
    plugin=np.divide(cells,estimated_count[:,:,None],where=estimated_count[:,:,None]>0,
                     out=np.broadcast_to(fallback,cells.shape).copy())
    results={}
    for name,law,estimate in zip(FORMAT,(initial,selected,selected,selected),(bitmap,bitmap,count_score,plugin)):
        error=estimate-target[:,None]
        conditional_bias=np.einsum("nj,njo->no",law,error)
        if name!="plugin":
            np.testing.assert_allclose(conditional_bias,0.,atol=1e-10,rtol=0)
        results[f"mse_{name}"]=np.einsum("nj,njo,njo->n",law,error,error)
        results[f"bias_{name}"]=(conditional_bias**2).sum(axis=1)

    reference=error_matrix(weights,D,initial)
    used=error_matrix(weights,D,selected)
    planned=np.linalg.norm(reference,ord=2,axis=(1,2))**2
    restricted=np.linalg.norm(reference*availability[:,:,None],ord=2,axis=(1,2))**2
    certificate=np.linalg.norm(used*availability[:,:,None],ord=2,axis=(1,2))**2
    ratio=np.divide(certificate,planned,out=np.ones(len(planned)),where=planned>0)
    exact_ratio=np.divide(certificate,restricted,out=np.ones(len(planned)),where=restricted>0)
    assert ratio.max()<=1.01+5e-10
    measured=embedding(weights)*availability[:,None,:,None]*scale[:,None,None,None]
    noise=np.einsum("nm,nmio,nmio->n",initial-selected,measured,measured)
    assert np.max(np.abs(noise))<1e-12
    results.update({"planned_cap_ratio":ratio,"restricted_cap_ratio":exact_ratio,
                    "white_noise_difference":np.abs(noise),
                    "empty_mask_probability":np.sum(selected*(estimated_count==0),axis=1)})
    return pd.DataFrame(results),diag


def site_job(item):
    site,raw,old,locked=item
    record,clock,available,num,total=prefix_windows(raw,2,old)
    count=available.sum(axis=1)
    keep=count>0
    forecasts=model_pair(record,old["reduced"],old["full"],limited)[keep,:18]
    data,diagnostics=decode(record.future[keep,:18],forecasts,available[keep],old,locked)
    days=(clock[keep].normalize()-pd.Timestamp(DATES[2][0])).days.to_numpy()
    data["cluster"]=days//28
    data["incomplete"]=count[keep]<18
    data["site"]=site
    by=["site","cluster","incomplete"]
    table=data.groupby(by).mean(numeric_only=True)
    table["windows"]=data.groupby(by).size()
    for col in ("planned_cap_ratio","restricted_cap_ratio","white_noise_difference"):
        table[col]=data.groupby(by)[col].max()
    counts={"site":site,"scheduled":total,"prefix_eligible":num,"all_target_missing":int((~keep).sum()),
            "complete":int((count==18).sum()),"partial":int(((count>0)&(count<18)).sum()),**diagnostics}
    return table.reset_index(),counts


def groups(table,status):
    if status is not None:
        table=table[table.incomplete==status]
    if status is None:
        keys=["site","cluster"]
        metrics=[f"{kind}_{method}" for kind in ("mse","bias") for method in FORMAT]
        weighted=table[metrics].multiply(table.windows,axis=0)
        weighted[keys]=table[keys]
        table=weighted.groupby(keys).sum().div(table.groupby(keys).windows.sum(),axis=0).reset_index()
    return table.groupby("cluster").mean(numeric_only=True)


def stats(frame,census):
    result={"sites":len(census),"scheduled":int(census.scheduled.sum()),"prefix_eligible":int(census.prefix_eligible.sum()),
            "all_target_missing":int(census.all_target_missing.sum()),"complete":int(census.complete.sum()),
            "partial":int(census.partial.sum()),"results":{}}
    generator=np.random.default_rng(652907)
    for label,status in (("partial",True),("complete",False),("all",None)):
        data=groups(frame,status)
        pooled=data.mean()
        boot=generator.integers(len(data),size=(50_000,len(data)))
        ratio=data[["mse_certified_bitmap","mse_independent_bitmap"]].to_numpy()[boot].mean(axis=1)
        rmse={name:float(np.sqrt(pooled[f"mse_{name}"])) for name in FORMAT}
        result["results"][label]={"clusters":len(data),"rmse":rmse,
            "mean_squared_conditional_bias":{name:float(pooled[f"bias_{name}"]) for name in FORMAT},
            "bitmap_ratio":rmse["certified_bitmap"]/rmse["independent_bitmap"],
            "bitmap_interval":np.quantile(np.sqrt(ratio[:,0]/ratio[:,1]),[.025,.975]).tolist(),
            "bitmap_clusters_improved":int((data.mse_certified_bitmap<data.mse_independent_bitmap).sum())}
    result["max_planned_cap_ratio"]=float(frame.planned_cap_ratio.max())
    result["max_restricted_cap_ratio"]=float(frame.restricted_cap_ratio.max())
    result["max_white_noise_difference"]=float(frame.white_noise_difference.max())
    output=json.dumps(result,indent=2,allow_nan=False)+"\n"
    (OUT/"native_availability.json").write_text(output)
    print(output,end="")


def test():
    check()
    old,locked=json.loads(FORECAST.read_text()),json.loads(FIT.read_text())
    raw=get_archive()
    assert locked["signature"]==signature() and sha(raw)==locked["archive_sha256"]
    banks=station_bytes(raw)
    inputs=[]
    for name in TEST:
        assert sha(banks[name])==old["member_sha256"][name]
        inputs.append((name,banks[name],old,locked))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(site_job,inputs))
    table=pd.concat([r[0] for r in rows],ignore_index=True)
    census=pd.DataFrame([r[1] for r in rows])
    table.to_csv(TABLE,index=False)
    census.to_csv(CENSUS,index=False)
    stats(table,census)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","fit","test","stats"))
    stage=parser.parse_args().stage
    if stage=="seal":
        seal()
    elif stage=="fit":
        fit()
    elif stage=="test":
        test()
    else:
        stats(pd.read_csv(TABLE,float_precision="round_trip"),pd.read_csv(CENSUS,float_precision="round_trip"))
