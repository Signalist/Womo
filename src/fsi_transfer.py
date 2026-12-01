"""Transfer the sealed pair test to fluid–structure interaction velocity recordings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pandas as pd
import requests
from selection_data import CONFIG,DATASET,META,ROOT,WEIGHTS,clip_path,fetch,install_asset,read
from selection_rules import sha
from menu_transfer import MODELS
from wake_stats import OUT

WINDOWS = CONFIG/"fsi_windows.json"
ASSETS = CONFIG/"fsi_assets.json"
LOCK = OUT/"fsi_lock.json"


def encode(path,data):
    payload = json.dumps(data,sort_keys=True,indent=2)+"\n"
    if path.exists() and path.read_text()!=payload:
        raise ValueError(f"Existing manifest differs: {path.name}")
    path.write_text(payload)


def index():
    from menu_recordings import index_shard
    dataset = read(META/"dataset.json")
    assert DATASET.rstrip("/").endswith(dataset["sha"])
    model_url = "https://huggingface.co/AI4Science-WestlakeU/RealPDEBench-models/resolve/"+WEIGHTS+"/"
    entries = []
    for key in ("remain_params_real.json","out_dist_test_params_real.json","mean_std.pt"):
        path = "fsi/"+key
        e = next(x for x in dataset["siblings"] if x["rfilename"]==path)
        raw = fetch(DATASET+path,e["size"])
        entries.append(dict(local=path,url=DATASET+path,size=e["size"],sha256=sha256(raw).hexdigest()))
    response = requests.get("https://huggingface.co/api/models/AI4Science-WestlakeU/RealPDEBench-models/revision/"+WEIGHTS,
                            params={"blobs":"true"},timeout=30)
    response.raise_for_status()
    model = response.json()
    assert model["sha"]==WEIGHTS
    for e in model["siblings"]:
        path = e["rfilename"]
        if path.startswith("fsi/deeponet/") and path.endswith(".pth"):
            entries.append(dict(local=path,url=model_url+path,size=e["size"],sha256=e["lfs"]["sha256"]))
    assert len(entries)==6
    encode(ASSETS,entries)
    for e in entries: install_asset(e,ROOT)
    hold = read(ROOT/"fsi/out_dist_test_params_real.json")
    seen = read(ROOT/"fsi/remain_params_real.json")
    test_re = {r.split("_")[0] for r in hold}
    ids = {r:"cal" for r in seen if r.split("_")[0] not in test_re}
    ids.update({r:"test" for r in hold})
    shards = [e for e in dataset["siblings"] if e["rfilename"].startswith("fsi/hf_dataset/real/data-")]
    with ThreadPoolExecutor(8) as pool:
        records = [r for g in pool.map(lambda e:index_shard(e,ids),shards) for r in g]
    assert {r["sim"] for r in records}==set(ids) and len(records)==len(ids)
    encode(WINDOWS,sorted(records,key=lambda r:(r["split"],r["sim"])))


def field(r):
    n,h,w = r["shape"]
    dest = clip_path("fsi",r["sim"],r["start"])
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True,parents=True)
        fields = []
        for k in ("u","v"):
            raw = fetch(DATASET+r["file"],4*n*h*w,(r[k+"_origin"]+4*r["start"]*h*w,r["file_size"]))
            fields.append(np.frombuffer(raw,"<f4").reshape(n,h,w))
        tmp = dest.with_suffix(".part.npy")
        np.save(tmp,np.stack(fields,-1))
        tmp.replace(dest)
    return np.load(dest,mmap_mode="r")


def acquire(stage):
    import torch
    from selection_forecasts import Operator,predictions
    if stage=="test":
        verify()
    for e in read(ASSETS): install_asset(e,ROOT)
    torch.set_num_threads(2)
    records = [r for r in read(WINDOWS) if r["split"]==stage]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda r:field(r).shape,records))
    models = {}
    rows = []
    for r in records:
        raw = field(r)
        digest = {k:sha256(raw[...,j].tobytes()).hexdigest() for j,k in enumerate(("u","v"))}
        uv = raw[:,::2,::2]
        h,w = uv.shape[1:3]
        rng = np.random.default_rng(int.from_bytes(sha256(r["sim"].encode()).digest()[:16],"little"))
        a,b = rng.choice(16,2,replace=False)
        yy,xx = np.indices((h,w))
        phase = 4*(yy%4)+xx%4
        refresh = phase==a
        label = phase==b if stage=="cal" else ~refresh
        prefix = np.pad(uv[:20],[(0,0),(0,0),(0,0),(0,1)])
        y = uv[30:,label].astype(float)
        for m in MODELS:
            if m not in models: models[m] = Operator("fsi",m,(20,h,w))
            p = predictions(models[m],prefix,uv[20:30,refresh],refresh,())
            mse = {k:np.square(v[:,label]-y).mean() for k,v in p.items()}
            change = p["O"][:,label].astype(float)-p["S"][:,label]
            assert all(np.isfinite(list(mse.values())))
            rows.append(dict(re=r["re"],sim=r["sim"],model=m,refresh=a,audit=b,**mse,
                             change2=np.square(change).mean(),fractional=1-mse["O"]/mse["S"],**digest))
    pd.DataFrame(rows).to_csv(OUT/f"fsi_{stage}.csv",index=False)


def lock():
    cal = pd.read_csv(OUT/"fsi_cal.csv")
    g = cal.groupby(["re","model"]).mean(numeric_only=True).groupby("model").mean()
    low = (np.sqrt(g.S)-np.sqrt(g.change2)).clip(lower=0)
    high = np.sqrt(g.S)+np.sqrt(g.change2)
    pairs = []
    for a,b in combinations(sorted(MODELS),2):
        pair = [a,b]
        pairs.append(dict(a=a,b=b,gain=g.fractional[pair].idxmax(),blind=g.B[pair].idxmin(),direct=g.O[pair].idxmin(),
                          bound=a if high[a]<low[b] else b if high[b]<low[a] else "abstain",
                          low_a=low[a],low_b=low[b],high_a=high[a],high_b=high[b]))
    encode(LOCK,dict(inputs={p.name:sha(p) for p in (ASSETS,WINDOWS,OUT/"fsi_cal.csv")},pairs=pairs))


def verify():
    sealed = read(LOCK)
    assert sealed["inputs"]=={p.name:sha(p) for p in (ASSETS,WINDOWS,OUT/"fsi_cal.csv")}
    return sealed


def stats():
    sealed = verify()
    t = pd.read_csv(OUT/"fsi_test.csv")
    costs = t.groupby(["re","model"]).mean(numeric_only=True)
    rows = []
    for re,g in costs.groupby(level="re"):
        g = g.droplevel("re")
        for p in sealed["pairs"]:
            winner = g.O[[p["a"],p["b"]]].idxmin()
            for rule in ("bound","blind","direct"):
                pick = p[rule]
                rows.append(dict(re=re,a=p["a"],b=p["b"],rule=rule,gain=p["gain"],pick=pick,winner=winner,
                                 prediction="abstain" if pick=="abstain" else "agreement" if pick==p["gain"] else "reversal",
                                 status="abstain" if pick=="abstain" else "correct" if pick==winner else "wrong"))
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT/"fsi_rank_calls.csv",index=False)
    counts = rows.groupby(["rule","prediction","status"]).size().rename("calls").reset_index()
    counts.to_csv(OUT/"fsi_rank_counts.csv",index=False)
    costs.groupby("model")[["B","S","O","fractional"]].mean().to_csv(OUT/"fsi_risks.csv")
    print(counts.to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("index","cal","lock","test","stats"))
    s = parser.parse_args().stage
    if s=="index": index()
    elif s=="lock": lock()
    elif s=="stats": stats()
    else: acquire(s)
