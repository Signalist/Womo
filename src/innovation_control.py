"""Execute matched real, zero-innovation and blind neural controls on paired plants."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
import torch

from matched_control import OUT, SPLITS, episode
from matched_neural_control import NeuralFilter, NeuralPlanner, SEEDS
from world import SYSTEMS

FRESH = {"fd":180000, "spectral":182000}
COUNT = 128


def batch(job):
    cohort, split, system, seed, ids = job
    torch.set_num_threads(1)
    model = NeuralPlanner(system, seed)
    # Archived blind and real-reading runs already exist on every retrospective episode.
    policies = ("self",) if cohort=="original" else ("blind","self","observed")
    return [dict(seed=seed,cohort=cohort,**row) for i in ids for row in
            episode(system,split,int(i),model,lambda:NeuralFilter(model),policies=policies)]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("cohort",choices=("original","fresh"))
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    jobs=[]
    for split,system,seed in product(FRESH,SYSTEMS,SEEDS):
        first=FRESH[split] if args.cohort=="fresh" else SPLITS[split][0]
        for ids in np.array_split(np.arange(first, first+COUNT),8):
            jobs.append((args.cohort,split,system,seed,ids))
    with ProcessPoolExecutor(args.workers) as pool:
        table=pd.DataFrame(row for group in pool.map(batch,jobs) for row in group)
    table.to_csv(OUT/f"innovation_{args.cohort}.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    print(len(table),"executions",table.timeouts.sum(),"timeouts",flush=True)


if __name__=="__main__":
    main()
