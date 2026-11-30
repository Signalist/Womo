"""Fresh matched intervention changing the historical input order."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd

from matched_control import OUT, PhysicalPlanner, episode
from observer import Filter
from world import SYSTEMS

START = {"fd":170000, "spectral":172000}
COUNT = 256


def permutation(episode_id):
    rng = np.random.default_rng([329781, episode_id])
    return np.r_[0,rng.permutation(np.arange(1,14)),14]


def evaluate(job):
    split, system, ids = job
    model = PhysicalPlanner(system)
    cfg = json.loads(Path("configs/selected.json").read_text())[system]["joint"]
    rows = []
    for i in ids:
        for order, indices in (("alternating",None),("shuffled",permutation(int(i)))):
            trials = episode(system,split,int(i),model,lambda:Filter(model,1,"joint",**cfg),
                             prefix_order=indices, layouts=("locked","crossed"))
            rows.extend(dict(order=order,**row) for row in trials)
    return rows


def summarize(raw):
    rng = np.random.default_rng(86517)
    rows = []
    for (split,system),d in raw.groupby(["split","system"]):
        p = d.pivot(index="id",columns=["order","layout","policy"], values="J")
        assert len(p)==COUNT and not p.isna().any().any()
        words = d.pivot(index=["id","layout","order"], columns="policy",values="actions")
        times = d.pivot(index=["id","layout","order"], columns="policy",values="timeouts")
        assert not ((words.blind!=words.commit)&(times.commit==0)&(times.blind==0)).any()
        def interaction(order):
            q=p[order]
            return q["locked","blind"]-q["locked","observed"]-q["crossed","blind"]+q["crossed","observed"]
        alt, shuffled = interaction("alternating"),interaction("shuffled")
        matrix=np.stack((alt,shuffled,alt-shuffled),axis=1)
        boot=[]
        for _ in range(240):
            ids = rng.integers(len(p),size=(250,len(p)))
            boot.append(matrix[ids].mean(axis=1))
        boot=np.concatenate(boot)
        for i,contrast in enumerate(("alternating","shuffled","alternating_minus_shuffled")):
            tail=.025 if i==0 else .05/16
            lo,hi=np.quantile(boot[:,i],[tail,1-tail])
            rows.append(dict(split=split,system=system,contrast=contrast,estimate=matrix[:,i].mean(),
                             lo=lo,hi=hi,family=1 if i==0 else 8,episodes=len(p),rollouts=len(d),
                             blind_commit_differ=int((words.commit!=words.blind).sum()),timeouts=int(d.timeouts.sum())))
    pd.DataFrame(rows).to_csv(OUT/"aperiodic_effects.csv",index=False)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("run","stats"))
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    path=OUT/"aperiodic.csv.gz"
    if args.mode=="run":
        jobs=[(s,plant,ids) for s,start in START.items() for plant in SYSTEMS
              for ids in np.array_split(np.arange(start,start+COUNT),16)]
        with ProcessPoolExecutor(args.workers) as pool:
            frame=pd.DataFrame(row for rows in pool.map(evaluate,jobs) for row in rows)
        frame.to_csv(path,index=False,compression=dict(method="gzip",mtime=0))
    else:
        summarize(pd.read_csv(path))
