"""Reconstruct paid choices at all forecast breakpoints and check nested budgets independently."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from switch_veto import CONFIG, DOMAINS, PAIRS, POLICIES, RESULTS, SHARES, WIDTH
from switch_veto_stats import frontier
from switch_veto_integer import solve
from veto_panels import simulation_stream, weather_stream


def direct_margins(f, known, p, share):
    """Independent checker: sum minimum losses at every model forecast on each missing site."""
    num, den = share
    # Represent all numbers independently of the acquisition program's scaled-integer representation.
    rows = [[Fraction(float(v)) for v in line] for line in f]
    seen = [None if np.isnan(v) else Fraction(float(v)) for v in known]
    bounds = []
    for j in range(3):
        lower = []
        for k in range(3):
            value = Fraction(0)
            for row,z in zip(rows,seen,strict=True):
                options = row if z is None else [z]
                value += min((den-num)*abs(row[p]-y)+num*abs(row[k]-y)-den*abs(row[j]-y)
                             for y in options)
            lower.append(value/(den*len(f)))
        bounds.append(min(lower))
    return bounds


def optimization_check(epoch, h, c, benefit, integer=False):
    ids = [i for i,v in enumerate(benefit) if v>0]
    times = np.unique(epoch)
    capacity = np.cumsum([float(sum(b for t,b in zip(epoch,h) if t==time)) for time in times])
    matrix = (np.asarray(epoch)[ids][None,:] <= times[:,None])*np.array([float(c[i]) for i in ids])
    value = np.array([float(benefit[i]) for i in ids])
    if integer:
        maximum = np.maximum(matrix.max(axis=1), capacity)
        maximum[maximum==0] = 1
        solved = milp(-value/value.max(), integrality=np.ones(len(ids)),
                      bounds=Bounds(0,1), constraints=LinearConstraint(matrix/maximum[:,None],-np.inf,capacity/maximum),
                      options={"mip_rel_gap":0.})
        assert solved.success
        pick = set(np.asarray(ids)[solved.x>.5])
        surplus = Fraction(0)
        for time in times:
            surplus += sum(v-(w if i in pick else 0) for i,(t,v,w) in enumerate(zip(epoch,h,c)) if t==time)
            assert surplus>=0
        return float(sum(benefit[i] for i in pick))
    solved = linprog(-value,A_ub=matrix,b_ub=capacity,bounds=(0,1))
    assert solved.success
    return -solved.fun


def theory():
    from switch_veto import exact_panel, margin
    rng = np.random.default_rng(919404)
    comparisons = lp_cases = 0
    for _ in range(60):
        menu = rng.integers(-4,5,(5,3))
        obs = rng.integers(-4,5,2)
        targets = list(product(*[set(row)|{-10,10} for row in menu[2:]]))
        losses = np.array([np.abs(menu-np.r_[obs,y][:,None]).sum(0) for y in targets])
        p = np.abs(menu[:2]-obs[:,None]).sum(0).argmin()
        gain = losses[:,[p]]-losses
        panel = exact_panel(menu[:2],obs,menu[2:],np.full(3,np.nan))
        for num,den in SHARES:
            for j in range(3):
                expected = Fraction(int((den*gain[:,j]-num*gain.max(1)).min()),5*den)
                assert margin(panel,p,j,num,den)==expected
                comparisons += 1
    for _ in range(80):
        epoch = sorted(rng.integers(0,4,7).tolist())
        h,c,b = [[Fraction(int(v)) for v in rng.integers(0,stop,7)] for stop in (5,9,11)]
        low,high = frontier(epoch,h,c,b)
        value = optimization_check(epoch,h,c,b)
        integral = max(sum(v*z for v,z in zip(b,x)) for x in product((0,1),repeat=7)
                       if all(sum((v-w*z) for e,v,w,z in zip(epoch,h,c,x) if e<=t)>=0 for t in set(epoch)))
        assert low<=integral<=high and abs(float(high)-value)<1e-8
        assert solve(epoch,h,c,b)[:2]==(integral,integral)
        lp_cases += 1
    # Completed corrections of 9 then 1. Keeping the first funds a veto of the second at eta=.9.
    h = [Fraction(9,10),Fraction(1,10)]
    c = [Fraction(9),Fraction(1)]
    profit = [Fraction(0),Fraction(1)]
    assert frontier([0,1],h,c,profit)==(1,1)
    assert frontier([0,1],h[::-1],c[::-1],profit[::-1])==(0, Fraction(1,10))
    return dict(brute_margin_comparisons=comparisons,integer_and_lp_oracles=lp_cases,
                late_gain_cannot_pay_early_veto=True)


def replay(name):
    fit = json.loads((CONFIG/f"switch_veto_{name}_fit.json").read_text())
    training = RESULTS/f"switch_veto_{name}_cal.csv.gz"
    assert sha256(training.read_bytes()).hexdigest()==fit["training_sha256"]
    cal = pd.read_csv(training,float_precision="round_trip")
    for key,width in WIDTH.items():
        x = cal.iloc[:,2:2+width].to_numpy()
        np.testing.assert_allclose(x.T@(x@fit["coefficients"][key]-cal.gain),0,atol=1e-9)
    t = pd.read_csv(RESULTS/f"switch_veto_{name}_test.csv.gz",float_precision="round_trip",
                    dtype={k:str for k in ("gain","oracle","h90","c90","h75","c75","h50","c50")})
    result = json.loads((RESULTS/f"switch_veto_{name}.json").read_text())
    stream,_ = weather_stream(True) if name=="weather" else simulation_stream(name,True)
    offset = direct_checks = 0
    balances = dict.fromkeys(POLICIES,Fraction(0))
    for batch in stream:
        n,m,_ = batch.hidden_f.shape
        a = t.iloc[offset:offset+n].reset_index(drop=True)
        assert (a.epoch==batch.epoch).all() and np.array_equal(a.group,batch.group)
        paid = np.full((n,m),np.nan)
        budget = m*((offset+n)//32-offset//32 if name=="weather" else 16)
        assert a.depth.sum()<=budget and a.whole_depth.sum()<=budget
        for i,d in enumerate(a.depth):
            order = sorted(range(m),key=lambda k: -np.ptp(batch.hidden_f[i,k]))
            for k in order[:d]:
                paid[i,k] = batch.read(i,k)
        free,post,ref = batch.project(paid)
        p,j = a.p.to_numpy(),a.j.to_numpy()
        assert np.array_equal(p,abs(batch.free_f-batch.free_y[:,:,None]).reshape(
            n,-1,3 if name=="weather" else 1,3).sum(2).sum(1).argmin(1))
        idx = np.arange(n)
        np.testing.assert_allclose(free[idx,p]-free[idx,j],a.free_contrast,rtol=1e-13,atol=1e-15)
        np.testing.assert_allclose(post[idx,p]-post[idx,j]-a.free_contrast,a.paid_increment,rtol=1e-13,atol=1e-15)
        for i in np.flatnonzero(a.resolved):
            f = np.vstack((batch.free_f[i],batch.hidden_f[i]))
            z = np.r_[batch.free_y[i],paid[i]]
            for share in SHARES:
                tag = str(100*share[0]//share[1])
                bounds = direct_margins(f,z,p[i],share)
                assert Fraction(a["h"+tag][i])==bounds[j[i]]
                assert Fraction(a["c"+tag][i])==bounds[j[i]]-bounds[p[i]]
                direct_checks += 1
        h = [Fraction(v) for v in a.h90]
        c = [Fraction(v) for v in a.c90]
        design = np.column_stack([((p==u)&(j==v)) for u,v in PAIRS]+[a.free_contrast,a.paid_increment])
        for key in POLICIES:
            if key=="raw":
                d = a.free_contrast.to_numpy()+a.paid_increment.to_numpy()
            else:
                model = key if key in WIDTH else "paid"
                d = design[:,:WIDTH[model]]@fit["coefficients"][model]
            money = sum(h)+(0 if key=="reset" else balances[key])
            candidates = [i for i in range(n) if p[i]!=j[i] and d[i]<0]
            order = sorted(candidates,key=lambda i:(int(c[i]!=0),Fraction(float(d[i]))/c[i] if c[i] else 0,i))
            expected = np.zeros(n,int)
            for i in order:
                if key=="unrestricted" or c[i]<=money:
                    expected[i] = 1
                    money -= c[i]
            assert np.array_equal(expected,a[key])
            balances[key] = money
        _,future,ref_mse,ok = batch.score(ref)
        assert np.array_equal(ok,a.scorable) and np.isfinite(future[ok]).all()
        np.testing.assert_array_equal(future,a[["future0","future1","future2"]].to_numpy())
        np.testing.assert_array_equal(ref_mse,a.reference.to_numpy())
        offset += n
    assert len(t)==offset
    integers = json.loads((RESULTS/f"switch_veto_{name}_integer.json").read_text())
    use = np.flatnonzero(t.resolved)
    e = t.epoch.to_numpy()[use]
    losses = t[["future0","future1","future2"]].fillna(0).to_numpy()
    idx = np.arange(len(t))
    benefit = (losses[idx,t.j]-losses[idx,t.p])[use]
    denom = losses[idx,t.j].sum()
    for num,den in SHARES:
        tag = str(100*num//den)
        g = [Fraction(v) for v in t.gain.iloc[use]]
        o = [Fraction(v) for v in t.oracle.iloc[use]]
        for mode,h,c in (("robust",[Fraction(v) for v in t["h"+tag].iloc[use]],
                         [Fraction(v) for v in t["c"+tag].iloc[use]]),
                         ("realized",[v-Fraction(num,den)*w for v,w in zip(g,o)],g)):
            independent = optimization_check(e,h,c,benefit)/denom
            reported = result["hindsight_relative_to_always"][tag][mode][1]
            np.testing.assert_allclose(independent,reported,atol=2e-8,rtol=1e-6)
            exact = integers[tag][mode]
            assert exact["exact"]
            mip = optimization_check(e,h,c,benefit,True)/denom
            np.testing.assert_allclose(mip,exact["relative_reduction"][0],atol=1e-10,rtol=1e-7)
    return dict(windows=offset,direct_receipts=direct_checks,policy_replays=len(POLICIES)*offset,
                independent_lp_frontiers=6,independent_integer_optima=6,training_rows=len(cal))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain",choices=("theory",*DOMAINS))
    domain = parser.parse_args().domain
    report = theory() if domain=="theory" else replay(domain)
    (RESULTS/f"switch_veto_{domain}_check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(domain,report,flush=True)
