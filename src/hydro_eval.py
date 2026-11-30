"""Execute released Re40 policies and swap complete action words within independent pairs."""
import argparse
import multiprocessing as mp
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = Path("data/hydro_public")
OUT = Path("results/icml")
CACHE = Path("cache/icml/hydro-jobs")
ACTORS = ("ppo", "gppo")


def initialize(reynolds=40):
    cpus = sorted(os.sched_getaffinity(0))
    rank = (mp.current_process()._identity or (1,))[-1] - 1
    os.sched_setaffinity(0, {cpus[rank % len(cpus)]})
    os.environ.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false")
    sys.path[:0] = [str(ROOT.resolve()), str((ROOT/"examples/jax/kolmogorov_gppo").resolve())]
    import evaluate as ev
    import jax
    import jax.numpy as jnp
    import numpy as np
    global RESET, STEP, POLICIES
    if reynolds != 40:
        ev.ENV = ev.KolmogorovFlow.extreme_events_re40(flow_config={"Re":reynolds})
    env = ev.env()
    p = env.default_params
    assert (env.n,float(env.flow.Re),float(p.action_time),round(float(p.dt),6)) == (64,float(reynolds),4.,.001)
    RESET = ev.reset_state()
    assert int(RESET[1].time)==0 and int(p.max_episode_steps)==100
    def native(state, action):
        obs, nxt, reward, _, info = env.step_env(jax.random.PRNGKey(0), state, action, p)
        return obs, nxt, reward, info["mean_dissipation"], info["control_cost"]
    STEP = jax.jit(native)
    net, template = ev.net_and_template()
    def actor(params, obs):
        dist, _ = net.apply(params,obs)
        return (p.min_action+p.max_action)/2 + (p.max_action-p.min_action)/2*jnp.tanh(dist.mean())
    infer = jax.jit(actor)
    from functools import partial
    POLICIES = {name:partial(infer,ev.load_params(ROOT/"policies/kolmogorov_re40"/name/"seed30/params.msgpack",template)) for name in ACTORS}
    POLICIES["zero"] = lambda obs:np.zeros(4,dtype=np.float32)


def start(i):
    import numpy as np
    obs, state = RESET
    if i >= 0:
        rng = np.random.default_rng([81651,i])
        for a in rng.uniform(-.4,.15,(4,4)).astype(np.float32):
            obs,state,*_ = STEP(state,a)
    return obs,state


def rollout(initial, actor, length, word=None):
    import numpy as np
    obs,state = initial
    records=[]
    for k in range(length):
        action = np.asarray(POLICIES[actor](obs) if word is None else word[k],dtype=np.float32)
        assert np.all(action>=np.float32(-.4)) and np.all(action<=np.float32(.15))
        obs_before=np.asarray(obs,dtype=np.float32)
        obs,state,reward,diss,penalty=STEP(state,action)
        cost,square,flow=-float(reward),float(penalty),float(diss)
        np.testing.assert_allclose([cost,square],[5*flow+2*square,action@action],rtol=1e-6,atol=1e-7)
        records.append((action,obs_before,cost,flow,square))
    return records


def job(item):
    import numpy as np
    actor, pair = item
    path = CACHE/f"{actor}_{pair}.npz"
    ids = [-1] if pair<0 else [2*pair,2*pair+1]
    init = [start(i) for i in ids]
    observed = [rollout(s, actor, 100 if pair<0 else 12) for s in init]
    records = [(ids[i],"observed",x) for i,x in enumerate(observed)]
    if pair>=0:
        for i,s in enumerate(init):
            word = [v[0] for v in observed[1-i]]
            records.append((ids[i],"donor",rollout(s,actor,12,word)))
    payload = {}
    for i,arm,r in records:
        for key,values in zip(("action","obs","cost","diss","penalty"),zip(*r)):
            payload[f"{i}_{arm}_{key}"]=np.stack(values)
    tmp=path.with_suffix(".part.npz")
    np.savez(tmp,**payload)
    tmp.replace(path)
    return path


def run(workers, resume):
    import numpy as np
    import pandas as pd
    CACHE.mkdir(exist_ok=True,parents=True)
    jobs=[(a,i) for i in range(16) for a in ACTORS]+[(a,-1) for a in (*ACTORS,"zero")]
    jobs=jobs[-3:]+jobs[:-3]
    todo=[item for item in jobs if not resume or not (CACHE/f"{item[0]}_{item[1]}.npz").is_file()]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context("spawn"),initializer=initialize) as pool:
        for file in pool.map(job,todo):
            print(file,flush=True)
    rows=[]
    for a,pair in jobs:
        with np.load(CACHE/f"{a}_{pair}.npz") as z:
            for key in z.files:
                if not key.endswith("_cost"):
                    continue
                i,arm,_=key.split("_")
                stem=f"{i}_{arm}_"
                for k,cost in enumerate(z[key]):
                    act=z[stem+"action"][k]
                    rows.append(dict(actor=a,pair=pair,start=int(i),arm=arm,step=k,cost=cost,
                                     dissipation=z[stem+"diss"][k],penalty=z[stem+"penalty"][k],
                                     **{f"a{j}":float(x) for j,x in enumerate(act)}))
    pd.DataFrame(rows).to_csv(OUT/"hydro_actions.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.workers,args.resume)
