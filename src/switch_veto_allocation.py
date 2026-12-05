"""Pointwise ceiling on terminal MAE guarantees over all purchases within the dispatch budgets."""
import argparse
from fractions import Fraction
from itertools import product
import json

import numpy as np
import pandas as pd

from switch_veto import DOMAINS, RESULTS
from switch_veto_allocation_check import check
from veto_panels import simulation_stream, weather_stream


def exact_data(arrays):
    bits = max(0,max(53-int(np.frexp(abs(v[v!=0]))[1].min()) for v in arrays if np.any(v!=0)))
    def as_integer(v):
        return np.fromiter((int(x) for x in np.ldexp(v,bits).flat),dtype=object,count=v.size).reshape(v.shape)
    return [as_integer(v) for v in arrays],2**bits


def geometry(free,y,menu,truth,p):
    row = np.arange(len(p))
    known = abs(free-y[:,:,None]).sum(axis=1)
    losses = abs(menu-truth[:,:,None])
    delta = abs(menu-menu[row,:,p][:,:,None])
    distance = abs(menu[:,:,:,None]-menu[:,:,None,:])
    return known[row,p,None]-known,losses[row,:,p][:,:,None]-losses,delta,distance


def profiles(geom, num, den):
    g, measured, delta, distance = geom
    n,m,_ = delta.shape
    floor = np.minimum(num*delta[:,:,None,:]-den*delta[:,:,:,None],
                       (den-num)*delta[:,:,None,:]-den*distance)
    improvement = den*measured[:,:,:,None]-num*measured[:,:,None,:]-floor
    base = den*g[:,:,None]-num*g[:,None,:]+floor.sum(axis=1)
    values = [None]*(m+1)
    # Depth-first traversal adds one newly acquired scalar to the current margin matrix.
    def subsets(start,depth,margin):
        best = margin.min(axis=2).max(axis=1)
        values[depth] = best if values[depth] is None else np.maximum(values[depth],best)
        for k in range(start,m):
            subsets(k+1,depth+1,margin+improvement[:,k])
    subsets(0,0,base)
    return np.column_stack(values)


def dispatch_opt(values,budget):
    dp = np.zeros(budget+1,dtype=values.dtype)
    for row in values:
        next_dp = dp+row[0]
        for d in range(1,min(len(row),budget+1)):
            next_dp[d:] = np.maximum(next_dp[d:],dp[:-d]+row[d])
        dp = next_dp
    return dp[-1]


def ceilings(arrays,p,epochs,budgets,grid=10000):
    geo = geometry(*arrays,p)
    chunks = np.cumsum(np.unique(epochs,return_counts=True)[1])[:-1]
    def optimum(data,num,den):
        vals = []
        # Slice by batches to bound memory for exact-object temporaries.
        for i in range(0,len(p),256):
            vals.append(profiles([v[i:i+256] for v in data],num,den))
        by_batch = np.split(np.concatenate(vals),chunks)
        return sum(dispatch_opt(v,b) for v,b in zip(by_batch,budgets,strict=True))
    low,high = 0,grid
    while high-low>1:
        mid = (low+high)//2
        if optimum(geo,mid/grid,1.)>=0:
            low=mid
        else:
            high=mid
    ints,unit = exact_data(arrays)
    exact = geometry(*ints,p)
    surplus = optimum(exact,low,grid)
    while surplus<0:
        low -= 1
        surplus = optimum(exact,low,grid)
    high = low+1
    while high<=grid:
        upper = optimum(exact,high,grid)
        if upper<0:
            break
        low,surplus = high,upper
        high += 1
    q = arrays[0].shape[1]+arrays[2].shape[1]
    return dict(lower=low/grid,upper=min(high,grid)/grid,
                lower_best_surplus=str(Fraction(surplus,unit*q*grid)),
                upper_best_surplus=str(Fraction(upper,unit*q*grid)) if high<=grid else None)


def small_games():
    rng = np.random.default_rng(919483)
    cases = 0
    for _ in range(36):
        f = rng.integers(-4,5,(3,3,3))
        y = rng.integers(-4,5,(3,3))
        p = abs(f[:,0]-y[:,0,None]).argmin(axis=1)
        geom = geometry(f[:,:1],y[:,:1],f[:,1:],y[:,1:],p)
        num,den = 3,7
        prices = profiles(geom,num,den)
        brute = []
        for i in range(3):
            options = []
            for seen in product((False,True),repeat=2):
                values = [[y[i,k+1]] if s else list(set(f[i,k+1])|{-8,8}) for k,s in enumerate(seen)]
                losses = np.array([abs(f[i]-np.r_[y[i,0],z][:,None]).sum(0) for z in product(*values)])
                gain = losses[:,[p[i]]]-losses
                options.append((sum(seen),int((den*gain-num*gain.max(1)[:,None]).min(0).max())))
            for d in range(3):
                assert prices[i,d]==max(v for k,v in options if k==d)
            brute.append(options)
        for b in range(7):
            expected = max(sum(v for _,v in x) for x in product(*brute) if sum(k for k,_ in x)<=b)
            assert dispatch_opt(prices,b)==expected
            cases += 1
    return dict(exhaustive_acquisition_and_action_games=cases)


def evaluate(domain):
    t = pd.read_csv(RESULTS/f"switch_veto_{domain}_test.csv.gz")
    stream,_ = weather_stream(True) if domain=="weather" else simulation_stream(domain,True)
    inputs = []
    budgets = []
    n_seen = 0
    for batch in stream:
        n,m,_ = batch.hidden_f.shape
        truth = np.array([[batch.read(i,k) for k in range(m)] for i in range(n)])
        inputs.append((batch.free_f,batch.free_y,batch.hidden_f,truth))
        budgets.append(m*((n_seen+n)//32-n_seen//32 if domain=="weather" else 16))
        assert np.array_equal(t.group[n_seen:n_seen+n].to_numpy(),batch.group)
        n_seen += n
    assert sum(budgets)==t.depth.sum()
    arrays = [np.concatenate(v) for v in zip(*inputs,strict=True)]
    result = ceilings(arrays,t.p.to_numpy(),t.epoch.to_numpy(),budgets)
    fixed = json.loads((RESULTS/f"switch_veto_{domain}_menu.json").read_text())
    assert result["upper"]>=fixed["lower"]
    ints,unit = exact_data(arrays)
    for side in ("lower","upper"):
        margin,spent,digest = check(ints,unit,t.p.to_numpy(),t.epoch.to_numpy(),budgets,Fraction(str(result[side])))
        assert margin==Fraction(result[f"{side}_best_surplus"])
        if side=="lower":
            result["witness_reads"] = spent
            result["witness_sha256"] = digest
    result.update(epochs=len(budgets),windows=n_seen,scalar_allowance=sum(budgets))
    (RESULTS/f"switch_veto_{domain}_allocation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(domain,result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain",choices=("theory",*DOMAINS))
    domain = parser.parse_args().domain
    if domain=="theory":
        result=small_games()
        (RESULTS/"switch_veto_allocation_check.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result,flush=True)
    else:
        evaluate(domain)
