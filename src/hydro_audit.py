"""Replay the scored words in native HydroGym and cross-check the independent NumPy actors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import sys
import numpy as np
import hydro_eval as h


def replay(item):
    actor,pair=item
    sys.path.insert(0,str((h.ROOT/"policies").resolve()))
    from load_policy import load_policy
    policy=None if actor=="zero" else load_policy(f"kolmogorov_re40/{actor}/seed30")
    errors=[0.,0.,0.]
    steps=0
    with np.load(h.CACHE/f"{actor}_{pair}.npz") as z:
        ids=[-1] if pair<0 else [2*pair,2*pair+1]
        for i in ids:
            initial=h.start(i)
            for arm in (["observed"] if pair<0 else ["observed","donor"]):
                pre=f"{i}_{arm}_"
                word=z[pre+"action"]
                if arm=="donor":
                    np.testing.assert_array_equal(word,z[f"{i^1}_observed_action"])
                records=h.rollout(initial,actor,len(word),word)
                for k,(action,obs,cost,diss,penalty) in enumerate(records):
                    errors[0]=max(errors[0],float(np.max(abs(obs-z[pre+"obs"][k]))))
                    errors[1]=max(errors[1],abs(cost-z[pre+"cost"][k]),abs(diss-z[pre+"diss"][k]),abs(penalty-z[pre+"penalty"][k]))
                    if arm=="observed" and policy is not None:
                        errors[2]=max(errors[2],float(np.max(abs(action-policy(obs)))))
                steps+=len(word)
    assert errors[0]<2e-6 and errors[1]<2e-6 and errors[2]<2e-6,errors
    return dict(actor=actor,pair=pair,steps=steps,max_obs=errors[0],max_native=errors[1],max_numpy_actor=errors[2])


def run(workers,watch):
    import time
    pending={(a,i) for a in h.ACTORS for i in range(16)} | {(a,-1) for a in (*h.ACTORS,"zero")}
    futures={}
    rows=[]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context("spawn"),initializer=h.initialize) as pool:
        while pending or futures:
            for item in sorted(pending.copy()):
                a,i=item
                if not (h.CACHE/f"{a}_{i}.npz").exists():
                    if watch: continue
                    raise FileNotFoundError(item)
                futures[pool.submit(replay,item)]=item
                pending.remove(item)
            for f,item in list(futures.items()):
                if f.done():
                    row=f.result()
                    rows.append(row)
                    del futures[f]
                    print(row,flush=True)
            if futures or pending: time.sleep(2)
    assert sum(r["steps"] for r in rows)==1836 and len(rows)==35
    (h.OUT/"hydro_replay.json").write_text(json.dumps(sorted(rows,key=lambda r:(r["actor"],r["pair"])),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    run(args.workers,args.watch)
