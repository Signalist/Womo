"""Train an action-conditioned latent observer on the same action words used in control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from matched_control import ALPHABET, bank_orders
from world import N, SYSTEMS, advance, parameters

SEEDS = (11,17,23,37,41)
RUNS = Path("runs/icml/learned")
SIZES = {"train": (160000,4096), "val": (166000,384)}
ORIGINS = (15,19,23,27)


def make_data(job):
    system, split = job
    start,count = SIZES[split]
    parts = []
    for ids in np.array_split(np.arange(start,start+count), count//64):
        x, old, g, masks, noise, _, _ = map(np.stack,zip(*[parameters(int(i),system,64,"fixed") for i in ids]))
        word = np.stack([np.random.default_rng([2309,int(i)]).choice(ALPHABET,4) for i in ids])
        actions = np.concatenate((old[:,:15], np.repeat(word,4,axis=1)),axis=1)
        seq = [x[...,::2].copy()]
        for u in actions.T:
            x = advance(x,u,g[:,0],system,4)
            seq.append(x[...,::2].copy())
        layouts = []
        for j,i in enumerate(ids):
            before = bank_orders(int(i), bool(i%2))
            layouts.append([np.concatenate((masks[j,0,banks],masks[j,0,16:32])) for banks in before.values()])
        parts.append((np.stack(seq,axis=1), actions, noise[:,:32], np.asarray(layouts)))
    records = {k:np.concatenate(v).astype(bool if k=="mask" else "float32")
               for k,v in zip(("fields","actions","noise","mask"),zip(*parts))}
    np.savez(Path("data")/f"words_{system}_{split}.npz",**records)


class LearnedObserver(nn.Module):
    def __init__(self, columns):
        super().__init__()
        self.initial = nn.Parameter(torch.zeros(48))
        self.dynamics = nn.Linear(97,48)
        self.decode = nn.Linear(48,columns)
        self.innovation = nn.Sequential(nn.Linear(48+2*N,80), nn.SiLU(), nn.Linear(80,48))

    def step(self, state, action):
        return state + .2 * self.dynamics(torch.cat((state,action,state*action),dim=-1)).tanh()

    def correct(self, state, reading, mask):
        residual = mask*(reading-self.decode(state)[:,:N])
        return state+self.innovation(torch.cat((state,residual,mask),dim=-1)).tanh()

    def loss(self, data, idx, layout, origin):
        y, a, noise, masks = (data[k][idx] for k in ("fields","actions","noise","mask"))
        mask = masks[torch.arange(len(idx)),layout].float()
        h = self.initial.expand(len(idx),-1)
        post = []
        for k in range(origin+1):
            if k: h = self.step(h,a[:,k-1:k])
            h = self.correct(h,y[:,k,0]+noise[:,k],mask[:,k])
            post.append(self.decode(h))
        actual = y.flatten(2)
        filtering = (torch.stack(post,1)-actual[:,:origin+1]).square().mean()
        forecast = []
        for k in range(origin,31):
            h = self.step(h,a[:,k:k+1])
            forecast.append(self.decode(h))
        future = (torch.stack(forecast,1)-actual[:,origin+1:]).square().mean()
        return future, filtering


def load_data(system,split):
    with np.load(Path("data")/f"words_{system}_{split}.npz") as z:
        return {k:torch.from_numpy(z[k]) for k in z.files}


def train(job):
    system,seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tr,va = (load_data(system,s) for s in SIZES)
    net = LearnedObserver(32 if system=="burgers" else 64)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=.0002)
    folder = RUNS/f"{system}_{seed}"
    folder.mkdir(parents=True,exist_ok=False)
    best = np.inf
    timer = monotonic()
    with (folder/"curve.csv").open("w",buffering=1) as out:
        log = csv.writer(out)
        log.writerow(["epoch","train","val","wall_s"])
        for epoch in range(60):
            losses = []
            for batch,idx in enumerate(torch.randperm(len(tr["actions"])).split(128)):
                layout = torch.randint(3,(len(idx),))
                origin = ORIGINS[(batch+epoch)%4]
                pred,obs = net.loss(tr,idx,layout,origin)
                loss = pred + .2*obs
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                losses.append(float(loss.detach()))
            schedule.step()
            with torch.no_grad():
                idx = torch.arange(len(va["actions"]))
                val = np.mean([float(net.loss(va,idx,(idx+offset)%3,origin)[0])
                               for offset,origin in enumerate(ORIGINS)])
            if val < best:
                best = val
                torch.save(net.state_dict(),folder/"best.pt")
            log.writerow([epoch+1,np.mean(losses),val,monotonic()-timer])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("build","train"))
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    phase = make_data if args.phase=="build" else train
    jobs = [(s,i) for i in (SIZES if args.phase=="build" else SEEDS) for s in SYSTEMS]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(phase,jobs))
