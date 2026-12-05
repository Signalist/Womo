"""Exact hindsight downstream frontier from prices of universally certified actions."""
from itertools import combinations, product
import argparse
import json

import numpy as np

from decision_share import RESULTS, SHARE, simulation, weather


def prices(public_loss, forecasts, truth, paid_depth):
    """Enumerate all subsets of a short panel, retaining each action's cheapest proof."""
    n,m,menu = forecasts.shape
    out = np.full((n,2,menu),m+1,dtype=np.int16)
    available = np.zeros((n,menu),bool)
    for start in range(0,n,384):
        end = min(n,start+384)
        f = forecasts[start:end]
        known = public_loss[start:end]
        p = known.argmin(1)
        rr = np.arange(end-start)
        outcome = truth[start:end]
        g0 = known[rr,p,None]-known
        dif = f-f[rr,:,p][:,:,None]
        distance = abs(dif)
        pair = abs(f[:,:,:,None]-f[:,:,None,:])
        loss = abs(f-outcome[:,:,None])
        gain = loss[rr,:,p][:,:,None]-loss
        depth = paid_depth[start:end]
        for col,alpha in enumerate((SHARE,1.)):
            worst = np.minimum(alpha*distance[:,:,None,:]-distance[:,:,:,None],
                               (1-alpha)*distance[:,:,None,:]-pair)
            for size in range(m+1):
                for subset in combinations(range(m),size):
                    mask = np.zeros(m,bool)
                    mask[list(subset)]=True
                    g = g0+gain[:,mask].sum(1)
                    margin = g[:,:,None]-alpha*g[:,None,:]+worst[:,~mask].sum(1)
                    allowed = (margin>=0).all(axis=2)
                    c = out[start:end,col]
                    np.minimum(c,size,out=c,where=allowed)
                    if col==0 and subset==tuple(range(size)):
                        same = depth==size
                        available[start:end][same] = allowed[same]
    return out,available


def optimize(cost, benefits, budget, maximum):
    """Multiple-choice knapsack with a free default action per window and a hard budget."""
    value = np.zeros(budget+1)
    # A nonpositive downstream benefit cannot beat keeping the provisional choice for free.
    feasible = (cost<=maximum) & (benefits>0)
    for i in np.flatnonzero(feasible.any(axis=1)):
        previous = value.copy()
        for j in np.flatnonzero(feasible[i]):
            c = int(cost[i,j])
            if c<=budget:
                np.maximum(value[c:],previous[:budget+1-c]+benefits[i,j],out=value[c:])
    return float(value[-1])


def check_optimizer():
    rng = np.random.default_rng(181040)
    for _ in range(200):
        costs = rng.integers(0,6,size=(5,3))
        gains = rng.integers(-4,9,size=(5,3))
        cap = int(rng.integers(1,13))
        best = 0
        for options in product(range(-1,3),repeat=5):
            a = np.array(options)
            active = np.flatnonzero(a>=0)
            c = costs[active,a[active]]
            if np.all(c<=4) and c.sum()<=cap:
                best = max(best,gains[active,a[active]].sum())
        assert optimize(costs,gains,cap,4)==best


def run(name):
    idx = ("weather","burgers","reaction").index(name)
    error,f,z,later,units,_ = weather("decision_share_weather.json") if not idx else simulation(name,idx-1)
    n,m,menu = f.shape
    public = error.reshape(n,4,-1,menu).sum(2).sum(1)
    p = public.argmin(1)
    order = np.argsort(-np.ptp(f,axis=2),axis=1,kind="stable")
    f = np.take_along_axis(f,order[:,:,None],axis=1)
    z = np.take_along_axis(z,order,axis=1)
    ledger = np.genfromtxt(RESULTS/f"decision_share_{name}.csv",delimiter=",",names=True)
    report = json.loads((RESULTS/f"decision_share_{name}.json").read_text())
    rr = np.arange(n)
    switched = ledger["share_action"].astype(int)
    resolved = ledger["share_resolved"].astype(bool)
    costs,available = prices(public,f,z,ledger["share_depth"].astype(int))
    assert np.all(available[rr[resolved],switched[resolved]])
    for col,field in enumerate(("price_share","price_exact")):
        np.testing.assert_array_equal(costs[:,col].min(axis=1),ledger[field])
    benefit = later[rr,p,None]-later
    current = public+abs(z[:,:,None]-f).sum(1)
    current_gain = current[rr,p,None]-current
    fixed = benefit[rr,switched].sum()
    # Reached windows must still meet the promised share, including when all choices worsen later loss.
    fixed_best = np.where(available[resolved],benefit[resolved],-np.inf).max(1).sum()
    assert fixed_best>=fixed-1e-12
    whole_cost = np.where(current_gain>=current_gain.max(1)[:,None],m,m+1)
    # Before buying a full panel a whole-window buyer may act for free if it has an exact public proof.
    whole_cost[costs[:,1]==0] = 0
    ceilings = {}
    budget = report["scalar_budget"]
    for tag,c in (("whole",whole_cost),("exact",costs[:,1]),("share",costs[:,0])):
        ceilings[tag] = optimize(c,benefit,budget,m)
    assert ceilings["whole"] <= ceilings["exact"]+1e-9 <= ceilings["share"]+2e-9
    assert ceilings["share"]+1e-9 >= fixed_best
    reference = report["whole"]["future_mse"]
    initial = report["future_provisional"]
    def summary(g):
        mse = initial-float(g)/n
        return dict(mse=mse,reduction_vs_whole=1-mse/reference)
    out = dict(reached_windows=int(resolved.sum()),
               reached_with_multiple_admissible=int((available[resolved].sum(1)>1).sum()),
               actual=summary(fixed),best_ties_same_transcript=summary(fixed_best),
               hindsight_paid={k:summary(v) for k,v in ceilings.items()},
               budget=budget,raw_forecasts=n,solver="multiple-choice integer knapsack")
    (RESULTS/f"decision_frontier_{name}.json").write_text(json.dumps(out,indent=2)+"\n")
    columns = [units.astype(np.int64),p,*costs[:,0].T,*costs[:,1].T,*available.T]
    np.savetxt(RESULTS/f"decision_frontier_{name}.csv",np.column_stack(columns).astype(np.int64),
               fmt="%d",delimiter=",",header="group,p,"+",".join(f"{k}_{j}" for k in ("cost_share","cost_exact","paid_admissible") for j in range(menu)),comments="")
    print(name,out,flush=True)

def abstention_on_paid_panels():
    """Grant an oracle the option to keep p after paying, waiving that window's share requirement."""
    results = {}
    for name in ("weather","burgers","reaction"):
        ledger = np.genfromtxt(RESULTS/f"decision_share_{name}.csv",delimiter=",",names=True)
        actions = np.genfromtxt(RESULTS/f"decision_frontier_{name}.csv",delimiter=",",names=True)
        assert np.array_equal(ledger["group"],actions["group"])
        assert np.array_equal(ledger["provisional"],actions["p"])
        report = json.loads((RESULTS/f"decision_share_{name}.json").read_text())
        costs = np.column_stack([ledger[f"future_mse_{j}"] for j in range(3)])
        safe = np.column_stack([actions[f"paid_admissible_{j}"] for j in range(3)]).astype(bool)
        safe &= ledger["share_resolved"][:,None].astype(bool)
        safe[np.arange(len(ledger)),ledger["provisional"].astype(int)] = True
        mse = float(np.where(safe,costs,np.inf).min(axis=1).mean())
        results[name] = dict(mse=mse,reduction_vs_whole=1-mse/report["whole"]["future_mse"])
    (RESULTS/"decision_abstention.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain",choices=("check","abstain","weather","burgers","reaction"))
    domain = parser.parse_args().domain
    if domain=="check":
        check_optimizer()
        print("200 budget optima match complete enumeration")
    elif domain=="abstain":
        abstention_on_paid_panels()
    else:
        run(domain)
