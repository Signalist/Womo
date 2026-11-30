"""Reevaluate final native PPO and GPPO fits on matched short horizons and swapped action words."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import multiprocessing as mp
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd

from flow_policy_train import ACTORS,RUNS,SEEDS
import hydro_eval as native
from long_flow import initial

DEPTH=12
CACHE=Path("cache/icml/trained-policy-eval")


def pack_fits():
    rows=[]
    for seed in SEEDS:
        for actor in ACTORS:
            folder=RUNS/actor/f"s{seed}"
            assert (folder/f"{actor}_DONE").read_text().strip()=="100"
            metrics=np.load(folder/f"{actor}_metrics.npz",allow_pickle=False)
            df=pd.DataFrame({k:v for k,v in metrics.items()})
            assert len(df)==100 and int(df.env_steps.iloc[-1])==4000
            assert np.isfinite(df.select_dtypes("number")).all().all()
            raw=pickle.loads((folder/f"{actor}_params.pkl").read_bytes())
            assert isinstance(raw,bytes)
            (folder/"final.msgpack").write_bytes(raw)
            df["seed"],df["actor"]=seed,actor
            df["weight_sha256"]=hashlib.sha256(raw).hexdigest()
            rows.append(df)
    pd.concat(rows,ignore_index=True).to_csv(native.OUT/"policy_seed_training.csv",index=False)


def init():
    native.initialize()
    import evaluate as ev
    import jax
    import jax.numpy as jnp
    net,template=ev.net_and_template()
    p=ev.env().default_params
    @jax.jit
    def infer(weights,obs):
        d,_=net.apply(weights,obs)
        return (p.max_action+p.min_action)/2+(p.max_action-p.min_action)/2*jnp.tanh(d.mean())
    for seed in SEEDS:
        for actor in ACTORS:
            weights=ev.load_params(RUNS/actor/f"s{seed}/final.msgpack",template)
            native.POLICIES[(seed,actor)]=partial(infer,weights)



def numpy_actor(path):
    """Read only the three actor layers and use the publisher's independent NumPy MLP."""
    from flax.serialization import msgpack_restore
    sys.path.insert(0,str((native.ROOT/"policies").resolve()))
    from load_policy import _mlp
    params=msgpack_restore(path.read_bytes())["params"]
    # Flax allocates the output module before evaluating its two-layer trunk.
    layers=[(params[f"Dense_{i}"]["kernel"].astype(float),params[f"Dense_{i}"]["bias"].astype(float)) for i in (1,2,0)]
    assert [w.shape for w,b in layers]==[(64,256),(256,256),(256,4)]
    def infer(obs):
        return -.125+.275*np.tanh(_mlp(layers,np.asarray(obs,dtype=float)))
    return infer


def execute(job):
    seed,actor,pair,replay=job
    target=CACHE/f"{seed}-{actor}-{pair}.npz"
    if replay:
        with np.load(target) as z: previous={k:z[k] for k in z.files}
        crosscheck=numpy_actor(RUNS/actor/f"s{seed}/final.msgpack")
        actor_error=0.
    payload={}; maxerr=0.
    for arm in ("observed","donor"):
        for i in (2*pair,2*pair+1):
            stem=f"{i}_{arm}_"
            if replay:word=previous[stem+"action"]
            elif arm=="observed":word=None
            else:word=payload[f"{i^1}_observed_action"]
            r=native.rollout(initial(i),(seed,actor),DEPTH,word)
            if replay and arm=="observed":
                independent=crosscheck(np.stack([record[1] for record in r]))
                actor_error=max(actor_error,float(np.max(abs(independent-word))))
            for j,field in enumerate(("action","obs","cost","diss","penalty")):
                values=np.stack([record[j] for record in r])
                payload[stem+field]=values
                if replay:maxerr=max(maxerr,float(np.max(abs(values-previous[stem+field]))))
    if replay:
        assert maxerr<2e-6 and actor_error<2e-6
        return dict(seed=seed,actor=actor,pair=pair,steps=4*DEPTH,max_difference=maxerr,max_numpy_actor=actor_error)
    tmp=target.with_suffix(".part.npz")
    np.savez(tmp,**payload);tmp.replace(target)
    return str(target)


def run(workers,replay):
    CACHE.mkdir(parents=True,exist_ok=True)
    jobs=[(s,a,p,replay) for s in SEEDS for a in ACTORS for p in range(6)]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context("spawn"),initializer=init) as pool:result=list(pool.map(execute,jobs))
    if replay:
        pd.DataFrame(result).to_csv(native.OUT/"policy_seed_replay.csv",index=False)
        return
    rows=[]
    for s,a,p,_ in jobs:
        with np.load(CACHE/f"{s}-{a}-{p}.npz") as z:
            for i in (2*p,2*p+1):
                for arm in ("observed","donor"):
                    stem=f"{i}_{arm}_"
                    act,cost,d,pen=[z[stem+k] for k in ("action","cost","diss","penalty")]
                    for k in range(DEPTH):
                        rows.append(dict(seed=s,actor=a,arm=arm,start=i,step=k,cost=cost[k],dissipation=d[k],
                                         penalty=pen[k],**{f"a{j}":v for j,v in enumerate(act[k])}))
    pd.DataFrame(rows).to_csv(native.OUT/"policy_seed_actions.csv.gz",index=False,compression={"method":"gzip","mtime":0})


def statistics():
    raw=pd.read_csv(native.OUT/"policy_seed_actions.csv.gz")
    old=pd.read_csv(native.OUT/"long_flow_actions.csv.gz").query("re==40 and step<12 and arm!='constant'").drop(columns="re").assign(seed=30)
    data=pd.concat([old,raw],ignore_index=True)
    assert len(data)==5*2*2*12*DEPTH and not data.duplicated(["seed","actor","start","arm","step"]).any()
    assert set(data.seed)=={30,31,32,33,34} and set(data.actor)==set(ACTORS) and set(data.arm)=={"observed","donor"}
    assert set(data.start)==set(range(12)) and set(data.step)==set(range(DEPTH))
    assert np.isfinite(data[["cost","dissipation","penalty","a0","a1","a2","a3"]]).all().all()
    k=["seed","actor","start","step"];a=[f"a{j}" for j in range(4)]
    o=data[data.arm=="observed"].set_index(k).sort_index()
    d=data[data.arm=="donor"].copy();d.start=d.start.astype(int)^1
    np.testing.assert_array_equal(o[a].values,d.set_index(k).sort_index()[a].values)
    np.testing.assert_allclose(data.cost,5*data.dissipation+2*data.penalty,rtol=1e-6,atol=1e-6)
    q=data.assign(pair=data.start//2).groupby(["seed","pair","actor","arm"]).cost.mean().unstack("arm")
    q["benefit"]=q.donor-q.observed
    changes=q.xs("gppo",level="actor")-q.xs("ppo",level="actor")
    q.groupby(["seed","actor"]).mean().to_csv(native.OUT/"policy_seed_costs.csv")
    rows=[]
    for n,subset in (("all",changes),("new",changes.drop(30,level="seed"))):
        z=subset[["observed","benefit"]].sort_index().to_numpy().reshape(-1,6,2)
        rng=np.random.default_rng(94381)
        draws=[]
        for _ in range(60):
            s=rng.integers(len(z),size=(1000,len(z)))
            i=rng.integers(6,size=(1000,6))
            draws.append(z[s[:,:,None],i[:,None,:]].mean((1,2)))
        lo,hi=np.quantile(np.concatenate(draws),[.025/2,1-.025/2],axis=0)
        for j,m in enumerate(("observed_cost","donor_benefit")):
            rows.append(dict(fits=n,contrast=m,estimate=z.mean((0,1))[j],lower=lo[j],upper=hi[j],
                             gp_lt_ppo_seeds=int((z.mean(1)[:,j]<0).sum()),seed_count=len(z)))
    df=pd.DataFrame(rows);df.to_csv(native.OUT/"policy_seed_contrasts.csv",index=False);print(df.to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["pack","run","replay","stats"]);p.add_argument("--workers",type=int,default=10)
    a=p.parse_args()
    if a.mode=="pack":pack_fits()
    elif a.mode=="stats":statistics()
    else:run(a.workers,a.mode=="replay")
