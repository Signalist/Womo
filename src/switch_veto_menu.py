"""Upper-limit what any deterministic assignment of issued forecasts can certify on the paid record."""
import argparse
from fractions import Fraction
from itertools import product
import json

import numpy as np
import pandas as pd

from switch_veto import DOMAINS, RESULTS, exact_panel, margin
from veto_panels import simulation_stream, weather_stream


def sharp_local(panel,p,num,den):
    value, _, neg_action = max((margin(panel,p,a,num,den),a==p,-a) for a in range(3))
    return value,-neg_action


def limits(panels, p, tolerance=100000):
    """A float proposes grid points; exact rational signs certify the primal and upper bound."""
    n = len(p)
    m = max(len(panel[1]) for panel in panels)
    gains = np.array([[(loss[i]-v)/scale for v in loss] for (loss,_,scale),i in zip(panels,p)])
    menu = np.zeros((n,m,3))
    for i,(_,hidden,scale) in enumerate(panels):
        if hidden:
            menu[i,:len(hidden)] = np.asarray(hidden,dtype=float)/scale
    distance = np.abs(menu[:,:,:,None]-menu[:,:,None,:])
    delta = np.abs(menu-menu[np.arange(n),:,p][:,:,None])
    def approximate(eta):
        h = gains[:,:,None]-eta*gains[:,None,:]
        h += np.minimum(eta*delta[:,:,None,:]-delta[:,:,:,None],
                        (1-eta)*delta[:,:,None,:]-distance).sum(axis=1)
        return h.min(2).max(1).sum()
    lo,hi = 0,tolerance
    while hi-lo>1:
        mid = (lo+hi)//2
        if approximate(mid/tolerance)>=0:
            lo = mid
        else:
            hi = mid
    def exact(tick):
        total = Fraction(0)
        actions = []
        for panel,incumbent in zip(panels,p,strict=True):
            val,action = sharp_local(panel,incumbent,tick,tolerance)
            total += val
            actions.append(action)
        return total,actions
    lower,actions = exact(lo)
    while lower<0:
        lo -= 1
        lower,actions = exact(lo)
    hi = lo+1
    while hi<=tolerance:
        upper,challenger = exact(hi)
        if upper<0:
            break
        lo,lower,actions = hi,upper,challenger
        hi += 1
    return dict(lower=lo/tolerance,upper=min(hi,tolerance)/tolerance, grid=tolerance,
                lower_worst_surplus=str(lower),upper_best_surplus=str(upper) if hi<=tolerance else None,
                alternative_actions=int(np.count_nonzero(np.asarray(actions)!=p)))


def check_breakpoints(panels,incumbents,ratio,chosen=None):
    """Direct losses on all three possible forecast breakpoints of each unread target."""
    num,den = ratio.as_integer_ratio()
    total = Fraction(0)
    for i,((loss,hidden,scale),p) in enumerate(zip(panels,incumbents,strict=True)):
        known = loss[p]-np.asarray(loss,dtype=object)
        contrast = den*known[:,None]-num*known[None,:]
        if hidden:
            f = np.asarray(hidden,dtype=object)
            distances = abs(f[:,:,None]-f[:,None,:])
            gain = distances[:,:,[p]]-distances
            contrast += (den*gain[:,:,:,None]-num*gain[:,:,None,:]).min(axis=1).sum(axis=0)
        bounds = contrast.min(axis=1)
        total += Fraction(max(bounds) if chosen is None else bounds[chosen[i]],den*scale)
    return total


def exhaustive():
    rng = np.random.default_rng(919467)
    nontrivial = improved = 0
    for _ in range(80):
        panels, inc, worlds = [],[],[]
        for i in range(3):
            f = rng.integers(-4,5,(3,3))
            z = rng.integers(-4,5,2)
            p = int(np.abs(f[0]-z[0]).argmin())
            cases = []
            for v in set(f[2])|{-9,9}:
                loss = np.abs(f-np.r_[z,v][:,None]).sum(0)
                cases.append((loss[p]-loss).tolist())
            worlds.append(cases)
            panels.append(exact_panel(f[:1],z[:1],f[1:],np.array([float(z[1]),np.nan])))
            inc.append(p)
        combos = [(rows,sum(max(row) for row in rows)) for rows in product(*worlds)]
        def quality(actions):
            # A zero-opportunity completion still forbids increasing current loss.
            if any(d==0 and sum(row[a] for row,a in zip(rows,actions))<0 for rows,d in combos):
                return -float("inf")
            return min((Fraction(sum(row[a] for row,a in zip(rows,actions)),d)
                        for rows,d in combos if d),default=Fraction(1))
        best = max(quality(a) for a in product(range(3),repeat=3))
        brute_at_half = max(min(sum(2*row[a]-max(row) for row,a in zip(rows,actions))
                                for rows in product(*worlds)) for actions in product(range(3),repeat=3))
        assert sum(sharp_local(panel,p,1,2)[0] for panel,p in zip(panels,inc))==Fraction(brute_at_half,6)
        bound = limits(panels,np.array(inc),1000)
        assert bound["lower"]<=float(best)<=bound["upper"],(best,bound)
        nontrivial += 0<best<1
        improved += best>quality(inc)
    assert nontrivial and improved
    return dict(enumerated_menus=80,interior_optima=nontrivial,strictly_better_than_incumbent=improved)


def evaluate(domain):
    t = pd.read_csv(RESULTS/f"switch_veto_{domain}_test.csv.gz",float_precision="round_trip")
    stream,_ = weather_stream(True) if domain=="weather" else simulation_stream(domain,True)
    panels = []
    for batch in stream:
        for i,menu in enumerate(batch.hidden_f):
            depth = t.depth[len(panels)]
            order = np.argsort(-np.ptp(menu,axis=1),kind="stable")[:depth]
            paid = np.full(len(menu),np.nan)
            for k in order:
                paid[k] = batch.read(i,k)
            panels.append(exact_panel(batch.free_f[i],batch.free_y[i],menu,paid))
    assert len(panels)==len(t)
    result = limits(panels,t.p.to_numpy())
    fixed = json.loads((RESULTS/f"switch_veto_{domain}_coverage.json").read_text())
    p = t.p.to_numpy()
    lower = Fraction(str(result["lower"]))
    upper = Fraction(str(result["upper"]))
    assert check_breakpoints(panels,p,lower)==Fraction(result["lower_worst_surplus"])
    assert check_breakpoints(panels,p,upper)==Fraction(result["upper_best_surplus"])<0
    attained = Fraction(fixed["paid"]["all"]["exact"])
    action = np.where(t.paid,p,t.j)
    assert check_breakpoints(panels,p,attained,action)==0 and upper>=attained
    result["whole_archive_breakpoint_checks"] = 3
    (RESULTS/f"switch_veto_{domain}_menu.json").write_text(json.dumps(result,indent=2)+"\n")
    print(domain,result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("domain",choices=("theory",*DOMAINS))
    name=parser.parse_args().domain
    if name=="theory":
        result=exhaustive()
        (RESULTS/"switch_veto_menu_check.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result)
    else:
        evaluate(name)
