"""Acquire chronologically separated pilot and confirmation windows from pinned releases."""
import argparse
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from buoyancy_fetch import FIELDS,RemoteHDF5
from selection_data import CONFIG,DATASET,ROOT,fetch,install_asset,read
from wake_stats import OUT

CACHE = Path("data/packet_value")
STAGES = ("bank","pilot","test","confirm")
STARTS = {"foil":(300,550,800,1050,1300,1900,1590,2060),"fsi":(300,550,800,1050,1300,1900,1590,2060),
          "convection":(4,26,48,96,132,166,116,184)}
MODELS = {"foil":("unet-finetune","deeponet-finetune"),"fsi":("deeponet-finetune","deeponet-numerical"),
          "convection":("UNetClassic","FNO")}


def cases(scene):
    if scene=="convection":
        return [dict(sim=f"Ra1e{e['log_ra']}-t{i}",group=e["log_ra"],trajectory=i,source=e)
                for e in read(CONFIG/"buoyancy_assets.json")["data"] for i in range(5)]
    if scene=="fsi":
        return [dict(sim=r["sim"],group=r["re"],source=r) for r in read(CONFIG/"fsi_windows.json") if r["split"]=="test"]
    source = {}
    for r in read(CONFIG/"foil_selection_windows.json"):
        if r["phase"]!="test": continue
        _,h,w = r["shape"]
        source[r["sim"]] = dict(sim=r["sim"],group=int(r["sim"].split("_")[0]),
                                 source=dict(shape=r["shape"],file=r["file"],file_size=r["file_size"],
                                     **{k+"_origin":r[k]["offset"]-4*h*w*r["start"] for k in ("u","v")}))
    return list(source.values())


def location(scene,sim,t):
    return CACHE/scene/f"{sim}-{t}.npy"


def prepare(job):
    scene,r,stage,t = job
    dest = location(scene,r["sim"],t)
    src = r["source"]
    if not dest.exists():
        if scene=="convection":
            n = 8 if stage=="bank" else 12
            with h5py.File(RemoteHDF5(src),"r") as h:
                assert h[FIELDS[0]].shape==(5,200,512,128)
                b,p,v = [h[k][r["trajectory"],t:t+n] for k in FIELDS]
                a = np.concatenate((b[...,None],p[...,None],v),axis=-1)
        else:
            n = 30 if stage=="bank" else 40
            _,h,w = src["shape"]
            arrays = []
            for k in ("u","v"):
                start = src[k+"_origin"]+4*h*w*t
                raw = fetch(DATASET+src["file"],4*n*h*w,(start,src["file_size"]))
                arrays.append(np.frombuffer(raw,"<f4").reshape(n,h,w))
            a = np.stack(arrays,-1)
        assert np.isfinite(a).all()
        dest.parent.mkdir(exist_ok=True,parents=True)
        tmp = dest.with_suffix(".part.npy")
        np.save(tmp,a)
        tmp.replace(dest)
    raw = np.load(dest,mmap_mode="r")
    return dict(sim=r["sim"],start=t,sha256=hashlib.sha256(raw).hexdigest(),shape=list(raw.shape))


def inputs(scene,stage):
    import pandas as pd
    if stage=="test":
        from packet_stats import verify_lock
        verify_lock(scene)
    if stage=="confirm":
        from three_direction import verify_axis
        verify_axis(scene)
    j = STAGES.index(stage)*2
    jobs = [(scene,r,stage,t) for r in cases(scene) for t in STARTS[scene][j:j+2]]
    executor = ProcessPoolExecutor if scene=="convection" else ThreadPoolExecutor
    with executor(6) as pool:
        hashes = list(pool.map(prepare,jobs))
    report=OUT/f"packet_{scene}_{stage}_inputs.csv"
    data=pd.DataFrame(hashes).sort_values(["sim","start"]).to_csv(index=False)
    if report.exists() and report.read_text()!=data:
        raise ValueError("Source windows disagree with the pinned field hashes")
    report.write_text(data)


def assets(scene):
    if scene=="convection":
        from buoyancy_fetch import ROOT as WELL
        entries = [(e,WELL) for e in read(CONFIG/"buoyancy_assets.json")["assets"]]
    else:
        entries = [(e,ROOT) for e in read(CONFIG/"selection_assets.json")
                   if e["local"].startswith("upstream/") or
                   (e["local"].startswith(scene+"/") and (e["local"].endswith("mean_std.pt") or
                    any(e["local"]==scene+"/"+m.replace("-","/")+".pth" for m in MODELS[scene])))]
        if scene=="fsi": entries += [(e,ROOT) for e in read(CONFIG/"fsi_assets.json")]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda arg:install_asset(*arg),entries))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scene",choices=MODELS)
    p.add_argument("stage",choices=(*STAGES,"assets"))
    a=p.parse_args()
    if a.stage=="assets": assets(a.scene)
    else: inputs(a.scene,a.stage)
