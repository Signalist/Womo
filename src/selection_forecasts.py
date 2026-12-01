"""Issue blind and same-computation restarts, then score a sparse audit phase and unseen sites."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

from selection_data import ROOT,CONFIG,BLOCK,SUB,clip_path,record_id,read
from wake_stats import OUT

REGIMES=("numerical","finetune","real")


def candidates(scene):
    families=("deeponet","unet") if scene=="foil" else ("deeponet",)
    return [f"{f}-{r}" for f in families for r in REGIMES]+["persistence"]


def phases(record):
    scene,sim,i=record["scene"],record["sim"],record["window"]
    key=(scene,sim,record["start"]) if scene=="foil" else (scene,record_id(sim)[0],i)
    salt="/".join(map(str,(*key,"observe-2026-11-30"))).encode()
    rng=np.random.default_rng(int.from_bytes(sha256(salt).digest()[:16],"little"))
    refresh,audit=rng.choice(16,size=2,replace=False)
    return int(refresh),int(audit)


class Operator:
    def __init__(self,scene,name,shape):
        self.scene,self.name=scene,name
        if name=="persistence":return
        sys.path.insert(0,str((ROOT/"upstream").resolve()))
        family,regime=name.split("-")
        nt,h,w=shape
        channels=5 if scene=="controlled_cylinder" else 3
        if family=="deeponet":
            from realpdebench.model.deeponet import DeepONet
            self.model=DeepONet((nt,h,w,channels),(nt,h,w,3),channels,3,p=64 if scene=="fsi" else 256,
                                dropout_rate=0 if scene=="foil" else .1,device="cpu")
        else:
            from realpdebench.model.unet import Unet3d
            self.model=Unet3d(dim=h,out_channels=3,dim_mults=(1,2,4),channels=channels,in_time=nt,out_time=nt)
        weights=torch.load(ROOT/scene/family/(regime+".pth"),map_location="cpu",weights_only=True)
        self.model.load_state_dict(weights["model_state_dict"],strict=True)
        self.model.eval()
        self.mi,self.mo,self.si,self.so=torch.load(ROOT/scene/"mean_std.pt",weights_only=True)
        assert len(self.mi)==channels and len(self.mo)==3 and torch.all(self.si>0) and torch.all(self.so>0)

    @torch.inference_mode()
    def __call__(self,history,condition):
        if self.name=="persistence":return np.repeat(history[-1:],len(history),axis=0)
        x=torch.from_numpy(history)
        if self.scene=="controlled_cylinder":
            b=torch.tensor(condition,dtype=x.dtype).expand(*x.shape[:-1],2)
            x=torch.cat((x,b),dim=-1)
        return (self.model(((x-self.mi)/self.si)[None])[0]*self.so+self.mo).numpy()


def predictions(operator,prefix,readings,refresh,cond):
    blind=operator(prefix,cond)
    k=len(prefix)//2
    restart=np.concatenate([prefix[k:],blind[:k]])
    updated=restart.copy()
    updated[k:,refresh,:2]=readings
    return {"B":blind[k:,...,:2],"S":operator(restart,cond)[:k,...,:2],"O":operator(updated,cond)[:k,...,:2]}


def evaluate(job):
    scene,name,records,threads=job
    torch.set_num_threads(threads)
    operator=None
    rows=[]
    response=[]
    for r in records:
        start,sim=r["start"],r["sim"]
        re,setting=record_id(sim)
        block=BLOCK[scene]; stride=SUB[scene]
        uv=np.load(clip_path(scene,sim,start),mmap_mode="r")[:,::stride,::stride]
        h,w=uv.shape[1:3]
        assert h%4==w%4==0
        if operator is None:operator=Operator(scene,name,(block,h,w))
        a,b=phases(r)
        yy,xx=np.indices((h,w));lattice=(yy%4)*4+xx%4
        prefix=np.zeros((block,h,w,3),dtype=np.float32);prefix[...,:2]=uv[:block]
        pred=predictions(operator,prefix,uv[block:block+block//2,lattice==a],lattice==a,(re,setting))
        truth=uv[-block//2:].astype(np.float64)
        if r["phase"]=="test":
            residual=truth-pred["S"]
            change=pred["O"].astype(np.float64)-pred["S"]
            for phase in range(16):
                if phase==a: continue
                cell=lattice==phase
                dr,dc=residual[:,cell],change[:,cell]
                response.append(dict(sim=sim,start=start,window=r["window"],re=re,model=name,phase=phase,
                                     count=dr.size,delta_squared=np.square(dc).sum(),dot=np.sum(dr*dc),
                                     self_squared=np.square(dr).sum(),observed_squared=np.square(dr-dc).sum()))
        for branch,v in pred.items():
            assert v.shape==truth.shape and np.isfinite(v).all()
            sq=(truth-v)**2
            for phase in range(16):
                if phase==a:continue
                m=lattice==phase
                rows.append(dict(scene=scene,split=r["phase"],sim=sim,re=re,setting=setting,
                                 window=r["window"],start=start,model=name,branch=branch,refresh=a,audit=b,
                                 phase=phase,count=sq[:,m].size,sse=sq[:,m].sum(),energy=(truth[:,m]**2).sum(),
                                 true_v2=(truth[:,m,1]**2).mean(),pred_v2=(v[:,m,1].astype("float64")**2).mean()))
    return rows,response


def run(scene,split,workers,threads):
    if split=="test":
        locked=OUT/f"{scene}_selection_lock.json"
        if not locked.is_file(): raise RuntimeError("Calibration decisions must be locked before confirmation")
        from selection_rules import check_lock
        check_lock(scene)
    records=[r for r in read(CONFIG/f"{scene}_selection_windows.json") if r["phase"]==split]
    # Several independent programs with one model per process keep peak memory bounded.
    cohorts=[list(group) for group in np.array_split(np.asarray(records,dtype=object),min(4,len(records)))]
    jobs=[(scene,model,g,threads) for model in candidates(scene) for g in cohorts]
    with ProcessPoolExecutor(workers) as pool:
        groups=list(pool.map(evaluate,jobs))
    if split=="test":
        response=pd.DataFrame([r for _,items in groups for r in items])
        assert len(response)==len(records)*len(candidates(scene))*15
        response.to_csv(OUT/f"{scene}_response.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    df=pd.DataFrame([r for items,_ in groups for r in items])
    assert len(df)==len(records)*len(candidates(scene))*3*15
    df.to_csv(OUT/f"{scene}_selection_{split}.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scene",choices=list(BLOCK));p.add_argument("split",choices=["cal","test"])
    p.add_argument("--workers",type=int,default=3);p.add_argument("--threads",type=int,default=2)
    a=p.parse_args();run(a.scene,a.split,a.workers,a.threads)
