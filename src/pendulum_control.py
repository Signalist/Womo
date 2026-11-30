"""Shared finite-word evaluation, scored by published Pendulum-v1 rewards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from feedback import DEADLINE
from matched_control import OUT
from pendulum_model import SEEDS, TORQUES, banks, environment, fit_directory, observer_model, scenario
from revision_stats import crossed_bootstrap

FIRST, COUNT = 198000, 256
POLICIES = ("constant","blind","self","observed")


def planner(model,initial,blocks,constant):
    h=initial
    costs=torch.zeros(len(h),dtype=h.dtype)
    alphabet=torch.as_tensor(TORQUES,dtype=h.dtype)
    for _ in range(blocks):
        torque=alphabet.repeat(len(h))
        h=h.repeat_interleave(5,dim=0)
        costs=costs.repeat_interleave(5)
        action=torque[:,None]/2
        for _ in range(4):
            estimate=model.readout(h)
            angle=torch.atan2(estimate[:,1],estimate[:,0])
            costs+=angle.square()+.1*(8*estimate[:,2]).square()+.001*torque.square()
            h=model.blind(h,action)
    if constant:
        # 0, 1111_base5, 2222_base5, ... enumerate exactly the five constant leaves.
        candidates=torch.arange(5)*(len(costs)-1)//4
        index=int(candidates[costs[candidates].argmin()])
    else:
        index=int(costs.argmin())
    digits=np.unravel_index(index,(5,)*blocks)
    return TORQUES[np.asarray(digits)]


def update(model,h,previous,observation,mask,noise,policy):
    u=torch.tensor([[previous/2]],dtype=h.dtype)
    prior=model.blind(h,u)
    if policy in ("blind","constant"):
        return prior
    mask_tensor=torch.as_tensor(mask[None],dtype=h.dtype)
    if policy=="self":
        reading=model.readout(prior)[:,:2]
    else:
        reading=torch.as_tensor((observation[:2]+noise)[None],dtype=h.dtype)
    return model.read(h,u,reading,mask_tensor)


def execute(model,initial,prefix_env,noise,masks,last_action,policy):
    env=deepcopy(prefix_env)
    h=initial
    pending=np.full(4,last_action)
    total=0.; timeouts=0; times=[]; words=[]; executed=[]
    observation=None
    for k in range(16):
        tick=perf_counter()
        if k:
            h=update(model,h,last_action,observation,masks[15+k],noise[15+k],policy)
        block,offset=divmod(k,4)
        if offset==0:
            word=planner(model,h,4-block,constant=policy=="constant" and block==0)
            ms=1000*(perf_counter()-tick)
            words.append(word.tolist());times.append(ms)
            if ms>1000*DEADLINE:
                timeouts+=1
            elif policy!="constant" or block==0:
                pending[block:]=word
            executed.append(float(pending[block]))
        last_action=float(pending[block])
        observation,reward,term,trunc,_=env.step(np.array([last_action],dtype=np.float32))
        assert not term and not trunc
        total-=reward
    env.close()
    return dict(policy=policy,J=total,actions=json.dumps(executed),proposed=json.dumps(words),
                timeouts=timeouts,boundary_ms=json.dumps(times),peak_ms=max(times))


def batch(job, variant=None, policies=POLICIES):
    seed,ids=job
    torch.set_num_threads(1)
    model=observer_model(variant).eval()
    model.load_state_dict(torch.load(fit_directory(variant)/str(seed)/"best.pt",weights_only=True,map_location="cpu"))
    model=model.double()
    env=environment()
    rows=[]
    with torch.inference_mode():
        for episode_id in ids:
            i=int(episode_id)
            prefix,noise=scenario(i)
            obs,_=env.reset(seed=i)
            recorded=[obs]
            for action in prefix:
                obs,_,_,_,_=env.step(np.array([action],dtype=np.float32))
                recorded.append(obs)
            for layout in ("locked","crossed"):
                masks=banks(layout)
                h=model.initial
                for k,obs in enumerate(recorded):
                    u=prefix[k-1] if k else 0.
                    h=model.read(h,torch.tensor([[u/2]],dtype=h.dtype),
                        torch.as_tensor((obs[:2]+noise[k])[None],dtype=h.dtype),
                        torch.as_tensor(masks[k:k+1],dtype=h.dtype))
                for policy in policies:
                    row=execute(model,h,env,noise,masks,prefix[-1],policy)
                    rows.append(dict(id=i,seed=seed,layout=layout,**row))
    env.close()
    return rows


def cost_components(means):
    constant,blind,self_read,seen=np.moveaxis(means,-1,0)
    return np.stack((100*(constant-blind)/constant,100*(blind-self_read)/constant,
        100*(self_read-seen)/constant,100*(constant-seen)/constant),axis=-1)


def stats():
    d=pd.read_csv(OUT/"pendulum_control.csv.gz")
    assert len(d)==COUNT*len(SEEDS)*2*4 and set(d.id)==set(range(FIRST,FIRST+COUNT))
    w=d.pivot(index=["seed","id"],columns=["layout","policy"],values="J")
    rng=np.random.default_rng(46711)
    rows=[]
    for layout in ("locked","crossed"):
        table=w[layout]
        values,dist=crossed_bootstrap(table,list(POLICIES),rng,cost_components)
        np.testing.assert_allclose(sum(values[:3]),values[3])
        for j,label in enumerate(("flexibility","correction","reading","total")):
            family=3 if label=="reading" else 1
            tail=.025/family
            lo,hi=np.quantile(dist[:,j],[tail,1-tail])
            rows.append(dict(layout=layout,contrast=label,estimate=values[j],lo=lo,hi=hi,family=family,
                             unit="percent_of_constant",**table.mean().to_dict()))
    keys=[(l,p) for l in ("locked","crossed") for p in ("self","observed")]
    difference=lambda m:(m[...,0]-m[...,1])-(m[...,2]-m[...,3])
    value,dist=crossed_bootstrap(w,keys,rng,difference)
    lo,hi=np.quantile(dist,[.025/3,1-.025/3])
    rows.append(dict(layout="locked_minus_crossed",contrast="reading_interaction",
                     estimate=value,lo=lo,hi=hi,family=3,unit="native_cost"))
    pd.DataFrame(rows).to_csv(OUT/"pendulum_effects.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("run","stats"))
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    if args.mode=="run":
        jobs=[(s,chunk) for s in SEEDS for chunk in np.array_split(np.arange(FIRST,FIRST+COUNT),16)]
        with ProcessPoolExecutor(args.workers) as pool:
            frame=pd.DataFrame(row for batch_rows in pool.map(batch,jobs) for row in batch_rows)
        frame.to_csv(OUT/"pendulum_control.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
        print(len(frame),"rollouts",frame.timeouts.sum(),"timeouts",flush=True)
    else:
        stats()
