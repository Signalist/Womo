"""Seal and replay a matched-station paired-decoder comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from native_air import FIT as ORIGINAL, PILOT, TRAIN, examples, get_archive, limited, sha, station_bytes, windows
from native_exchange import optimize
from native_exchange_weather import model_pair
from native_menu import probabilities
from native_menu_weather import BASIS
from native_neighbors import anchors, evaluate_pair
from native_slack import geometry


PROTOCOL=Path("configs/icml/native_neighbors.md")
LOCK=PROTOCOL.with_suffix(".json")
FIT=PROTOCOL.with_name("native_neighbors_fit.json")
OUT=Path("results/icml")
PAIRS=(("Gucheng","Wanliu"),("Guanyuan","Wanshouxigong"),("Nongzhanguan","Tiantan"))
NAMES=("baseline","clipped","free")


def signature():
    files=("native_air","native_exchange","native_exchange_weather","native_menu","joint_decode",
           "native_slack","native_neighbors","native_neighbors_air")
    paths=[PROTOCOL,ORIGINAL,*(Path("src")/f"{file}.py" for file in files)]
    return {str(p):sha(p.read_bytes()) for p in paths}


def seal():
    with LOCK.open("x") as stream:
        json.dump({"signature":signature(),"pairs":PAIRS},stream,indent=2)
        stream.write("\n")


def check():
    assert json.loads(LOCK.read_text())=={"signature":signature(),"pairs":list(map(list,PAIRS))}


def forecast(raw, phase, old):
    z,t,count=windows(raw,phase)
    r=examples(z,t,np.asarray(old["center"]),np.asarray(old["scale"]))
    forecast=model_pair(r,old["reduced"],old["full"],limited)[:,:18]
    signal=r.future[:,:18]
    return t,forecast,signal,count


def fit():
    check()
    raw=get_archive()
    bank=station_bytes(raw)
    old=json.loads(ORIGINAL.read_text())
    assert sha(raw)==old["archive_sha256"]
    develop={}
    for site in TRAIN+PILOT:
        t,f,y,_=forecast(bank[site],0,old)
        develop[site]=pd.DataFrame(y-f[:,:,2],index=t)
    center=np.mean([v.mean().to_numpy() for v in develop.values()],axis=0)
    moments=[]
    counts={}
    for (s,a),(t,b) in combinations(develop.items(),2):
        common=a.index.intersection(b.index)
        x,y=a.loc[common].to_numpy()-center,b.loc[common].to_numpy()-center
        one,two=np.concatenate((x,y),axis=1),np.concatenate((y,x),axis=1)
        moments.append((one.T@one+two.T@two)/(2*len(common)))
        counts[f"{s}-{t}"]=len(common)
    locked={"signature":signature(),"archive_sha256":old["archive_sha256"],
            "center":center.tolist(),"moment":np.mean(moments,axis=0).tolist(),"development_pairs":counts}
    with FIT.open("x") as stream:
        json.dump(locked,stream,indent=2,allow_nan=False)
        stream.write("\n")


def match(a,b):
    ta,fa,ya,_=a
    tb,fb,yb,_=b
    t=ta.intersection(tb)
    day=(t.normalize()-pd.Timestamp("2015-03-01")).days.to_numpy()
    retain=day<364
    t=t[retain]
    index_a=ta.get_indexer(t)
    index_b=tb.get_indexer(t)
    return np.stack((fa[index_a],fb[index_b]),axis=1),np.stack((ya[index_a],yb[index_b]),axis=1),day[retain]


def laws(contrast,local):
    p=probabilities(contrast,local)
    _,h,c=geometry(contrast,p)
    return np.stack([optimize(draw,base,between,local,.01)[0] for draw,base,between in zip(p,h,c)])


def worker(item):
    names, pair, old, locked=item
    forecast_pair,truth,day=match(*[forecast(blob,1,old) for blob in pair])
    d=-forecast_pair@BASIS/9
    residual=truth-forecast_pair[:,:,:,2]-locked["center"]
    moment=np.asarray(locked["moment"])
    maps=anchors(moment)
    p=laws(d.reshape(-1,18,2),moment[:18,:18]).reshape(-1,2,9)
    runs=[evaluate_pair(contrast,q,r,moment,maps) for contrast,q,r in zip(d,p,residual)]
    var=np.stack([res[0] for res in runs])
    check=np.array([res[2:] for res in runs])
    records=[]
    for h in range(13):
        pick=day//28==h
        n=int(pick.sum())
        entry={"pair":"/".join(names),"cluster":h,"windows":n}
        if n:
            for k,name in enumerate(NAMES):
                entry[f"mse_{name}"]=float(var[pick,k].sum()/n**2)
            report=check[pick]
            entry.update({"mean_step":float(report[:,0].mean()),"maximum_noise_increase":float(report[:,1].max()),
                          "maximum_free_cap":float(report[:,2].max()),"maximum_clipped_cap":float(report[:,3].max()),
                          "mean_realized_interaction":float(report[:,4].mean()),
                          "maximum_free_noise_increase":float(report[:,5].max())})
        records.append(entry)
    return records


def summarize(table):
    valid=table[table.windows>0]
    data=valid.groupby("cluster").mean(numeric_only=True)
    rng=np.random.default_rng(762399)
    sample=rng.integers(len(data),size=(50_000,len(data)))
    rmse={name:float(np.sqrt(data[f"mse_{name}"].mean())) for name in NAMES}
    result={"pairs":int(table.pair.nunique()),"time_clusters":len(data),"paired_windows":int(valid.windows.sum()),
            "scheduled_pairs":3*13*56,"rmse":rmse,"ratio":{},
            "mean_step":float(data.mean_step.mean()),"maximum_noise_increase":float(valid.maximum_noise_increase.max()),
            "maximum_unclipped_variance_ratio":float(valid.maximum_free_cap.max()),
            "maximum_unclipped_noise_increase":float(valid.maximum_free_noise_increase.max()),
            "maximum_variance_ratio":float(valid.maximum_clipped_cap.max())}
    for name in NAMES[1:]:
        keys=[f"mse_{name}","mse_baseline"]
        pooled=data[keys].to_numpy()[sample].mean(axis=1)
        result["ratio"][name]={"estimate":rmse[name]/rmse["baseline"],
                              "interval":np.quantile(np.sqrt(pooled[:,0]/pooled[:,1]),[.025,.975]).tolist(),
                              "clusters_improved":int((data[keys[0]]<data[keys[1]]).sum())}
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    (OUT/"native_neighbors.json").write_text(text)
    print(text,end="")


def test():
    check()
    locked=json.loads(FIT.read_text())
    assert locked["signature"]==signature()
    old=json.loads(ORIGINAL.read_text())
    archive=get_archive()
    assert sha(archive)==locked["archive_sha256"]
    bank=station_bytes(archive)
    for name in set(sum(PAIRS,())):
        assert sha(bank[name])==old["member_sha256"][name]
    jobs=[(pair,[bank[name] for name in pair],old,locked) for pair in PAIRS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(worker,jobs))
    table=pd.DataFrame(sum(results,[]))
    table.to_csv(OUT/"native_neighbors_batches.csv",index=False)
    summarize(table)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","fit","test","stats"))
    mode=parser.parse_args().mode
    if mode=="seal":
        seal()
    elif mode=="fit":
        fit()
    elif mode=="test":
        test()
    else:
        summarize(pd.read_csv(OUT/"native_neighbors_batches.csv",float_precision="round_trip"))
