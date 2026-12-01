"""Intervene on identical Burgers states with three legal commands."""
import argparse
import json
import numpy as np
import pandas as pd
from feedback import plant_step
from selection_rules import sha
from wake_stats import OUT
from world import N,forcing,grid,parameters

ACTIONS = ("continue","coast","reverse")
LOCK = OUT/"switch_horizon_lock.json"
CAL = OUT/"switch_horizon_cal.csv"
TEST = OUT/"switch_horizon_test.csv"


def prefix(split,spectral):
    first = 185000 if split=="cal" else 186000
    ids = np.arange(first,first+64)
    n = 96 if spectral else 128
    states,commands,gains,masks,noise,_,_ = map(np.stack,zip(*[parameters(int(i),"burgers",n,"fixed") for i in ids]))
    gain = gains[:,0]
    for t in range(15):
        states = plant_step(states,commands[:,t],gain,"burgers",spectral)
    last = commands[:,14]
    actions = np.stack((last,np.zeros_like(last),-last),axis=1)
    bank = masks[:,0,15]
    y = states[:,0,::n//N]+noise[:,15]
    projection = (np.where(bank,y,0)*forcing(grid(N))).sum(1)/bank.sum(1)
    picks = np.argmin(actions*projection[:,None],axis=1)
    return ids,states,actions,gain,[ACTIONS[j] for j in picks]


def execute(split,spectral):
    ids,states,actions,gain,_ = prefix(split,spectral)
    records = []
    for j,rule in enumerate(ACTIONS):
        branch = states.copy()
        energy = np.zeros(len(ids))
        for k in range(1,13):
            branch = plant_step(branch,actions[:,j],gain,"burgers",spectral)
            energy += np.mean(branch[:,0]**2,axis=1)
            if k in (1,12):
                records.extend(dict(episode=int(i),solver="fourier" if spectral else "fd",action=rule,
                                    command=float(a),steps=k,cost=float(v/k)) for i,a,v in zip(ids,actions[:,j],energy))
    return records


def lock():
    c = pd.DataFrame(execute("cal",False))
    c.to_csv(CAL,index=False)
    constant = {str(n):str(g.groupby("action").cost.mean().idxmin()) for n,g in c.groupby("steps")}
    probes = {}
    for spec in (False,True):
        ids,_,_,_,picks = prefix("test",spec)
        probes["fourier" if spec else "fd"] = dict(zip(map(str,ids),picks))
    encoded = json.dumps(dict(calibration_sha256=sha(CAL),constant=constant,probes=probes),sort_keys=True,indent=2)+"\n"
    if LOCK.exists() and encoded!=LOCK.read_text():
        raise ValueError("Existing switching decisions differ")
    LOCK.write_text(encoded)


def verify():
    sealed = json.loads(LOCK.read_text())
    assert sha(CAL)==sealed["calibration_sha256"]
    return sealed


def stats():
    p = verify()
    d = pd.read_csv(TEST)
    costs = d.pivot(index=["solver","episode","steps"],columns="action",values="cost")
    records = []
    for (solver,ep,n),row in costs.iterrows():
        choices = {f"cal_{k}":v for k,v in p["constant"].items()}
        choices.update(probes=p["probes"][solver][str(ep)],**{a:a for a in ACTIONS})
        for name,a in choices.items():
            records.append(dict(solver=solver,episode=ep,steps=n,rule=name,action=a,best=row.idxmin(),
                                cost=row[a],regret=row[a]-row.min(),hit=row[a]==row.min()))
    r = pd.DataFrame(records)
    r.to_csv(OUT/"switch_horizon_decisions.csv",index=False)
    means = r.groupby(["solver","steps","rule"]).agg(cost=("cost","mean"),regret=("regret","mean"),hits=("hit","sum")).reset_index()
    means.to_csv(OUT/"switch_horizon_means.csv",index=False)
    ordered = costs.rank(axis=1).unstack("solver")
    equal = np.all(ordered.xs("fd",level="solver",axis=1)==ordered.xs("fourier",level="solver",axis=1),axis=1)
    audit = [{"steps":int(n),"same_all_three":int(g.sum()),"episodes":len(g)} for n,g in equal.groupby("steps")]
    rng = np.random.default_rng(74034)
    points = []
    for n in (1,12):
        by_ep = r[(r.solver=="fd")&(r.steps==n)].pivot(index="episode",columns="rule",values="cost")
        diff = by_ep.probes-by_ep[f"cal_{n}"]
        lo,hi = np.quantile(rng.choice(diff,(60000,len(diff))).mean(1),[.025,.975])
        points.append(dict(steps=n,probe_minus_fixed=diff.mean(),lower=lo,upper=hi))
    (OUT/"switch_horizon_audit.json").write_text(json.dumps(dict(solver_ranks=audit,paired=points),indent=2)+"\n")
    print(means[means.solver=="fd"].to_string(index=False),audit,points)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("lock","test","stats"))
    mode = parser.parse_args().stage
    if mode=="lock": lock()
    elif mode=="test":
        verify()
        pd.DataFrame(execute("test",False)+execute("test",True)).to_csv(TEST,index=False)
    else: stats()
