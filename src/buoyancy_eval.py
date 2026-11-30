"""Supply measured or self-predicted velocity to two released one-step convection models."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from safetensors.torch import load_file

from buoyancy_fetch import RA, ROOT
from wake_stats import OUT

MODELS=("FNO","UNetClassic","persistence")


def scales():
    stats=yaml.safe_load((ROOT/"stats.yaml").read_text())
    order=yaml.safe_load((ROOT/"rayleigh_benard.yaml").read_text())["field_names"]
    assert dict(order)=={0:["buoyancy","pressure"],1:["velocity_x","velocity_y"],2:[]}
    return tuple(torch.tensor([d["buoyancy"],d["pressure"],*d["velocity"]],dtype=torch.float32)
                 for d in (stats["mean"],stats["std"]))


def load_model(name):
    if name=="persistence":
        return None
    sys.path.insert(0,str((ROOT/"upstream").resolve()))
    from the_well.benchmark.models.fno import FNO
    from the_well.benchmark.models.unet_classic import UNetClassic
    cls={"FNO":FNO,"UNetClassic":UNetClassic}[name]
    path=ROOT/name
    model=cls(**json.loads((path/"config.json").read_text()))
    model.load_state_dict(load_file(path/"model.safetensors"),strict=True)
    return model.eval()


def advance(model, history, steps):
    frames=[]
    for _ in range(steps):
        if model is None:
            pred=history[-1]
        else:
            # Official channels-first formatter stacks (time, component) in this order.
            x=history.permute(0,3,1,2).reshape(1,16,512,128).contiguous()
            pred=model(x)[0].permute(1,2,0)
        frames.append(pred)
        history=torch.cat((history[1:], pred.unsqueeze(0)),dim=0)
    return torch.stack(frames)


@torch.inference_mode()
def score(job):
    ra,name,threads=job
    torch.set_num_threads(threads)
    model=load_model(name)
    mu,sd=scales()
    with np.load(ROOT/"clips"/f"Ra1e{ra}.npz") as z:
        fields=torch.from_numpy(z["fields"])
    rows=[]
    for i,native in enumerate(fields):
        mask=torch.zeros((512,128),dtype=torch.bool)
        mask[i%4::4,(2*i+1)%4::4]=True
        states=(native[:4]-mu)/sd
        blind=advance(model,states,8)
        self_prediction=advance(model,blind[:4].clone(),4)
        torch.testing.assert_close(blind[4:],self_prediction,rtol=0,atol=0)
        catch=blind[:4].clone()
        catch[...,2:][:,mask]=(native[4:8,...,2:][:,mask]-mu[2:])/sd[2:]
        observed=advance(model,catch,4)
        truth=native[8:12,...,2:][:,~mask].double()
        energy=float(truth.square().sum())
        for policy,pred in (("blind",blind[4:]),("self",self_prediction),("observed",observed)):
            result=pred[...,2:][:,~mask]*sd[2:]+mu[2:]
            diff=result.double()-truth
            sq=diff.square().sum(dim=(0,1)).tolist()
            assert np.isfinite(sq).all() and energy>0
            rows.append(dict(log_ra=ra,trajectory=i,model=name,policy=policy,count=truth.numel(),
                             sse_u=sq[0],sse_v=sq[1],energy=energy))
    return rows


def run(workers,threads):
    jobs=[(ra,name,threads) for ra in RA for name in MODELS]
    with ProcessPoolExecutor(workers) as pool:
        data=pd.DataFrame(row for cohort in pool.map(score,jobs) for row in cohort)
    data.to_csv(OUT/"buoyancy_trajectories.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    run(args.workers,args.threads)
