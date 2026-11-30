"""Verify the budget-matched intervention from executions and independent flat enumeration."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np
import pandas as pd

from branches import spectral_step
from matched_control import ALPHABET, BLOCK, OUT, PhysicalPlanner, SPLITS, bank_orders, optimal_word
from world import DT, N, advance, forcing, grid, parameters


def verify_tree():
    rng=np.random.default_rng(9193)
    worst=0.
    for system in ("burgers","reaction"):
        model=PhysicalPlanner(system)
        for count in range(1,5):
            for _ in range(8):
                x=np.r_[model.init+rng.normal(0,.18,model.dim),rng.uniform(.4,1.6)][None]
                target=rng.normal(0,.4,model.dim)
                plan,minimum=optimal_word(model,x,target,count)
                words=np.asarray(list(product(ALPHABET,repeat=count)))
                states=np.repeat(x,len(words),axis=0)
                costs=np.zeros(len(words))
                for actions in np.repeat(words,4,axis=1).T:
                    states=model.step(states,actions)
                    error=((states[:,:-1]-target)**2).mean(1)
                    costs+=DT*(error+.012*actions**2)
                best=np.argmin(costs+error)
                np.testing.assert_array_equal(plan,words[best])
                worst=max(worst,abs((costs+error)[best]-minimum))
    assert worst<1e-10
    return worst


def replay(job):
    name,split,system=job
    df=pd.read_csv(OUT/f"{name}_{split}.csv.gz")
    df=df[df.system==system]
    if "seed" not in df:df=df.assign(seed=0)
    count=512 if name=="matched" else 128
    start=SPLITS[split][0]
    ids=np.arange(start,start+count)
    assert set(df.id)==set(ids) and len(df)==count*9*df.seed.nunique()
    assert not df.duplicated(["id","seed","layout","policy"]).any()
    assert set(df.layout)=={"locked","crossed","random"} and set(df.policy)=={"observed","commit","blind"}
    proposals=df.assign(first_word=df.proposed.map(lambda w:tuple(json.loads(w)[0])))
    assert (proposals.groupby(["id","seed","layout"]).first_word.nunique()==1).all()
    worst = replay_executions(df, split, system, ids)
    return dict(model=name,split=split,system=system,executions=len(df),worst_abs_error=float(worst),
                timeouts=int(df.timeouts.sum()))


def replay_executions(df, split, system, ids):
    n=128 if split=="fd" else 96
    worst=0.
    def plant(x,a,g):
        return advance(x,a,g,system,12) if split=="fd" else spectral_step(x,a,g,system)
    for block in np.array_split(ids,len(ids)//32):
        x,a,g,banks,_,_,_=map(np.stack,zip(*[parameters(int(i),system,n,"fixed") for i in block]))
        for j,i in enumerate(block):
            for seq in bank_orders(int(i),n==96).values():
                np.testing.assert_array_equal(np.bincount(seq),[8,8])
                assert np.all(banks[j,0,seq].sum(axis=1)==4)
        for k in range(15):x=plant(x,a[:,k],g[:,0])
        signs=np.array([np.random.default_rng([613,int(i)]).choice([-1.,1.]) for i in block])
        target=np.zeros_like(x[...,::n//N])
        target[:,0]=signs[:,None]*.55*forcing(grid(N))
        selected=df[df.id.isin(block)]
        for _,sub in selected.groupby(["layout","policy","seed"]):
            sub=sub.set_index("id").loc[block]
            commands=np.stack(sub.actions.map(json.loads))
            assert commands.shape==(len(block),4)
            assert np.isin(commands,ALPHABET).all() or (sub.timeouts>0).any()
            u=np.repeat(commands,BLOCK,axis=1)
            current=x.copy()
            integral=np.zeros(len(block))
            for act in u.T:
                current=plant(current,act,g[:,0])
                error=np.mean((current[...,::n//N]-target)**2,axis=(1,2))
                integral+=DT*(error+.012*act**2)
            worst=max(worst,np.max(abs(sub.J-integral-error)),np.max(abs(sub.energy-DT*(u*u).sum(1))))
    assert worst<1e-10
    return float(worst)


if __name__=="__main__":
    jobs=list(product(("matched","neural"),("fd","spectral"),("burgers","reaction")))
    proof=verify_tree()
    with ProcessPoolExecutor(8) as pool:audits=list(pool.map(replay,jobs))
    (OUT/"matched_audit.json").write_text(json.dumps(dict(brute_tree_error=proof,plant_replays=audits),indent=2))
