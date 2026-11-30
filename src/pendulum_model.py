"""Offline GRU training on the standard Gymnasium Pendulum-v1 equations."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from matched_neural_control import SEEDS

TORQUES = np.arange(-2.,3.)
FIT = Path("runs/icml/pendulum")
SIZES = {"train":(190000,4096),"val":(195000,384)}
ORIGINS = (15,19,23,27)
SCALE = np.array([1.,1.,8.], dtype=np.float32)


def environment():
    import gymnasium as gym
    if gym.__version__ != "1.1.1":
        raise RuntimeError("Use the pinned Gymnasium 1.1.1 environment.")
    return gym.make("Pendulum-v1")


def scenario(episode_id):
    actions = np.random.default_rng([75119,episode_id]).choice(TORQUES,15)
    noise = np.random.default_rng([75120,episode_id]).normal(0,.05,(32,2))
    return actions,noise


def banks(layout):
    t=np.arange(32)
    seq=t%2
    if layout=="crossed":
        seq[:16]=(t[:16]//2)%2
    return np.eye(2,dtype=np.float32)[seq]


def build(split):
    first,count=SIZES[split]
    env=environment()
    states=[]; commands=[]; errors=[]
    for i in range(first,first+count):
        prefix,noise=scenario(i)
        word=np.random.default_rng([75121,i]).choice(TORQUES,4)
        actions=np.r_[prefix,np.repeat(word,4)]
        obs,_=env.reset(seed=i)
        trajectory=[obs]
        for u in actions:
            obs,_,_,_,_=env.step(np.array([u],dtype=np.float32))
            trajectory.append(obs)
        states.append(trajectory); commands.append(actions); errors.append(noise)
    env.close()
    np.savez(Path("data")/f"pendulum_words_{split}.npz",
             states=np.asarray(states,dtype=np.float32)/SCALE,
             actions=np.asarray(commands,dtype=np.float32)/2,
             noise=np.asarray(errors,dtype=np.float32))


class PendulumGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial=nn.Parameter(torch.zeros(1,32))
        self.cell=nn.GRUCell(5,32)
        self.readout=nn.Linear(32,3)

    def blind(self,h,action):
        return self.cell(torch.cat((action,h.new_zeros(len(h),4)),dim=1),h)

    def read(self,h,action,reading,mask):
        return self.cell(torch.cat((action,mask*reading,mask),dim=1),h)

    def loss(self,data,ids,layouts,origin):
        state,actions,noise=(data[key][ids] for key in ("states","actions","noise"))
        masks=data["masks"][layouts]
        h=self.initial.expand(len(ids),-1)
        prefix=[]
        for k in range(origin+1):
            u=actions[:,k-1:k] if k else state.new_zeros(len(ids),1)
            h=self.read(h,u,state[:,k,:2]+noise[:,k],masks[:,k])
            prefix.append(self.readout(h))
        filtering=(torch.stack(prefix,1)-state[:,:origin+1]).square().mean()
        future=[]
        for k in range(origin,31):
            h=self.blind(h,actions[:,k:k+1])
            future.append(self.readout(h))
        prediction=(torch.stack(future,1)-state[:,origin+1:]).square().mean()
        return prediction,filtering


class MatchedPendulumGRU(PendulumGRU):
    def __init__(self, centered):
        super().__init__()
        self.register_buffer("centered", torch.tensor(centered), persistent=False)

    def read(self, h, action, reading, mask):
        prior = self.blind(h, action)
        expected = self.readout(prior)[:, :2]
        measured_update = super().read(h, action, reading, mask)
        self_update = super().read(h, action, expected, mask)
        centered_update = prior + (measured_update - self_update)
        return torch.where(self.centered, centered_update, measured_update)


def observer_model(variant):
    if variant is None:
        return PendulumGRU()
    if variant not in ("ordinary", "centered"):
        raise ValueError(variant)
    return MatchedPendulumGRU(centered=variant == "centered")


def fit_directory(variant):
    if variant is None:
        return FIT
    return FIT.parent / "pendulum_observers" / variant


def train(seed, variant=None):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    datasets=[]
    for split in ("train","val"):
        with np.load(Path("data")/f"pendulum_words_{split}.npz") as z:
            d={k:torch.from_numpy(z[k]) for k in z.files}
        d["masks"]=torch.from_numpy(np.stack([banks(l) for l in ("locked","crossed")]))
        datasets.append(d)
    tr,va=datasets
    model=observer_model(variant)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=.0002)
    checkpoint=fit_directory(variant)/str(seed)
    checkpoint.mkdir(parents=True,exist_ok=False)
    best=np.inf
    with (checkpoint/"curve.csv").open("w",buffering=1) as dest:
        out=csv.writer(dest);out.writerow(["epoch","train","val"])
        for epoch in range(60):
            losses=[]
            for batch,idx in enumerate(torch.randperm(len(tr["actions"])).split(128)):
                layouts=torch.randint(2,(len(idx),))
                forecast,hist=model.loss(tr,idx,layouts,ORIGINS[(batch+epoch)%4])
                loss=forecast+.2*hist
                opt.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                losses.append(loss.detach().item())
            schedule.step()
            with torch.no_grad():
                idx=torch.arange(len(va["actions"]))
                val=np.mean([model.loss(va,idx,(idx+j)%2,t)[0].item() for j,t in enumerate(ORIGINS)])
            out.writerow([epoch+1,np.mean(losses),val])
            if val<best:
                best=val
                torch.save(model.state_dict(),checkpoint/"best.pt")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("build","train"))
    args=parser.parse_args()
    if args.mode=="build":
        for split in SIZES:build(split)
    else:
        with ProcessPoolExecutor(5) as pool:list(pool.map(train,SEEDS))
