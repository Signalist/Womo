"""Compare checkpoint feedback with independent replay and a constant schedule over a native episode."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import pandas as pd
import hydro_eval as native

CACHE=Path("cache/icml/long-flow")
RE=(40,32,48)
FIELDS=("action","obs","cost","diss","penalty")
STEPS=96


def controls():
    previous=pd.read_csv(native.OUT/"hydro_actions.csv.gz").query("start>=0 and arm=='observed'")
    assert len(previous)==2*32*12
    return {a:g[[f"a{j}" for j in range(4)]].mean().to_numpy(dtype=np.float32)
            for a,g in previous.groupby("actor")}


def initial(i):
    obs,state=native.RESET
    for a in np.random.default_rng([294308,i]).uniform(-.4,.15,(4,4)).astype(np.float32):
        obs,state,*_=native.STEP(state,a)
    return obs,state


def path(re,actor,arm,i):
    return CACHE/f"{re}-{actor}-{arm}-{i}.npz"


def execute(job):
    re,actor,arm,i,fixed,replay=job
    file=path(re,actor,arm,i)
    if replay:
        with np.load(file) as z: word=z["action"]
    elif arm=="observed":
        word=None
    elif arm=="constant":
        word=np.tile(fixed,(STEPS,1))
    else:
        with np.load(path(re,actor,"observed",i^1)) as z:word=z["action"]
    r=native.rollout(initial(i),actor,STEPS,word)
    values=dict(zip(FIELDS,map(np.stack,zip(*r))))
    if replay:
        with np.load(file) as z:
            maximum=max(float(np.max(abs(v-z[k]))) for k,v in values.items())
        assert maximum<2e-6, (file,maximum)
        return dict(re=re,actor=actor,arm=arm,start=i,max_difference=maximum)
    tmp=file.with_suffix(".part.npz")
    np.savez(tmp,**values)
    tmp.replace(file)
    return file


def run(workers,replay,resume,watch=False):
    CACHE.mkdir(parents=True,exist_ok=True)
    fixed=controls()
    rows=[]
    for re in RE:
        with ProcessPoolExecutor(workers,mp_context=mp.get_context("spawn"),initializer=native.initialize,initargs=(re,)) as pool:
            for arm in ("observed","donor","constant"):
                if replay and watch:
                    while not all(path(re,a,arm,i).exists() for a in native.ACTORS for i in range(12)):
                        time.sleep(10)
                jobs=[(re,a,arm,i,fixed[a],replay) for i in range(12) for a in native.ACTORS
                      if replay or not resume or not path(re,a,arm,i).exists()]
                for result in pool.map(execute,jobs):
                    if replay: rows.append(result)
                print(re,arm,"verified" if replay else "complete",flush=True)
    if replay:
        pd.DataFrame(rows).to_csv(native.OUT/"long_flow_replay.csv",index=False)
        return
    for re in RE:
        for a in native.ACTORS:
            for arm in ("observed","donor","constant"):
                for i in range(12):
                    with np.load(path(re,a,arm,i)) as z:
                        action,cost,diss,penalty=[z[k] for k in ("action","cost","diss","penalty")]
                    for k in range(STEPS):
                        rows.append(dict(re=re,actor=a,arm=arm,start=i,step=k,cost=cost[k],
                                         dissipation=diss[k],penalty=penalty[k],
                                         **{f"a{j}":v for j,v in enumerate(action[k])}))
    pd.DataFrame(rows).to_csv(native.OUT/"long_flow_actions.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--replay",action="store_true")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--watch",action="store_true",help="Replay each finished cohort while the main program runs")
    args=p.parse_args()
    run(args.workers,args.replay,args.resume,args.watch)
