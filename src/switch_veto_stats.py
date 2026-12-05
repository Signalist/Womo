"""Compute conditional deployment contrasts and hindsight limits on the same paid observations."""
import argparse
from fractions import Fraction
from itertools import accumulate
import json
from math import lcm

import numpy as np
import pandas as pd

from switch_veto import CONFIG, DOMAINS, POLICIES, RESULTS, SHARES


def frontier(epoch, base, cost, profit):
    """Return integer-feasible and fractional-optimal profits under every prefix constraint."""
    unit = lcm(*(v.denominator for v in (*base, *cost)))
    capacity = [0]*(int(max(epoch))+1)
    for t, h in zip(epoch, base, strict=True):
        capacity[t] += int(h*unit)
    budget = list(accumulate(capacity))
    prices = [int(c*unit) for c in cost]
    good = sorted((i for i,v in enumerate(profit) if v>0),
                  key=lambda i:(prices[i]!=0, -profit[i]/prices[i] if prices[i] else 0))
    def allocate(split):
        available = budget.copy()
        returned = Fraction(0)
        whole_items = Fraction(0)
        for i in good:
            t, price = epoch[i], prices[i]
            if not price:
                whole_items += profit[i]
                returned += profit[i]
                continue
            amount = min(price, min(available[t:]))
            if amount == price:
                whole_items += profit[i]
            elif not split:
                continue
            if amount:
                returned += profit[i]*amount/price
                available[t:] = [v-amount for v in available[t:]]
        assert min(available)>=0
        return returned, whole_items
    upper, rounded = allocate(True)
    lower = max(rounded, allocate(False)[0])
    assert lower <= upper
    return lower, upper


def compare(losses, groups, domain):
    """Resample paired scores at fixed deployed actions; missing outcomes carry no score."""
    rng = np.random.default_rng(919410+DOMAINS.index(domain))
    totals = np.zeros((20000, losses.shape[1]))
    if domain=="weather":
        _, inverse = np.unique(groups,return_inverse=True)
        agg = np.stack([np.bincount(inverse,weights=col) for col in losses.T],axis=1)
        strata = [agg]
    else:
        assert np.array_equal(groups,np.arange(3830000,3832048))
        stratum = 4*(groups>=3831024)+groups%4
        strata = [losses[stratum==i] for i in range(8)]
    for pool in strata:
        for start in range(0,20000,250):
            chosen = rng.integers(len(pool),size=(250,len(pool)))
            totals[start:start+250] += pool[chosen].sum(axis=1)
    reductions = 1-losses[:,0].sum()/losses[:,1:].sum(0)
    intervals = np.quantile(1-totals[:,0,None]/totals[:,1:], [.05/6,1-.05/6],axis=0)
    return [{"relative_reduction":float(r), "interval":ab.tolist()} for r,ab in zip(reductions,intervals.T)]


def evaluate(name):
    t = pd.read_csv(RESULTS/f"switch_veto_{name}_test.csv.gz",float_precision="round_trip",
                    dtype={k:str for k in ("gain","oracle","h90","c90","h75","c75","h50","c50")})
    scored = t.scorable.to_numpy(bool)
    resolved = t.resolved.to_numpy(bool)
    changed = t.j.to_numpy()!=t.p.to_numpy()
    groups = t.group.to_numpy()
    times, epoch = np.unique(t.epoch,return_inverse=True)
    ids = np.arange(len(t))
    y = t[["future0","future1","future2"]].to_numpy()
    y[~scored] = 0
    p, j = t.p.to_numpy(),t.j.to_numpy()
    always, incumbent = y[ids,j],y[ids,p]
    yes = np.array(t.paid,bool)
    veto_mse = np.where(yes,incumbent,always)
    whole = y[ids,t.whole.to_numpy()]
    free_mse = np.where(t.free,incumbent,always)
    contrasts = compare(np.column_stack((veto_mse,always,whole,free_mse)),groups,name)
    fit = json.loads((CONFIG/f"switch_veto_{name}_fit.json").read_text())
    out = dict(eligible=len(t),scorable=int(scored.sum()),groups=int(len(np.unique(groups))),
               scorable_groups=int(len(np.unique(groups[scored]))),epochs=len(times),
               resolved=int(resolved.sum()),changes=int(changed.sum()),changed_scorable=int((changed&scored).sum()),
               scalar_spend=int(t.depth.sum()),whole_spend=int(t.whole_depth.sum()),
               missing_label_spend=int(t.depth[~scored].sum()),missing_label_whole_spend=int(t.whole_depth[~scored].sum()),
               changed_fit=fit["changed_scored"],compared_with=dict(zip(("always","whole","free"),contrasts)),
               primary_pass=bool(contrasts[0]["relative_reduction"]>=.01 and contrasts[0]["interval"][0]>0),
               practical_pass=bool(contrasts[1]["relative_reduction"]>=.02 and contrasts[1]["interval"][0]>0),
               mse_always=always.sum()/scored.sum(),mse_whole=whole.sum()/scored.sum(),
               mse_provisional=incumbent.sum()/scored.sum(),mse_direct_reference=float(t.reference.mean()),
               mse_fixed=(y.sum(0)/scored.sum()).tolist())
    h = [Fraction(v) for v in t.h90]
    c = [Fraction(v) for v in t.c90]
    gain = [Fraction(v) for v in t.gain]
    oracle = [Fraction(v) for v in t.oracle]
    worst = sum(oracle)
    profit = [Fraction(float(a))-Fraction(float(b)) for a,b in zip(always,incumbent,strict=True)]
    denominator = sum(Fraction(float(v)) for v in always)
    out["always_current_share"] = float(sum(gain)/worst)
    out["policies"] = {}
    for key in POLICIES:
        veto = t[key].to_numpy(bool)
        surplus = [Fraction(0)]*len(times)
        for i in np.flatnonzero(resolved):
            surplus[epoch[i]] += h[i]-(c[i] if veto[i] else 0)
        trajectory = list(accumulate(surplus))
        if key=="reset":
            assert min(surplus)>=0
        if key!="unrestricted":
            assert min(trajectory)>=0
        assert not np.any(veto & ~changed)
        acted = np.where(veto,incumbent,always)
        rescued = sum(profit[i] for i in np.flatnonzero(veto & (always>incumbent)))
        net = sum(profit[i] for i in np.flatnonzero(veto))
        out["policies"][key] = dict(vetoed=int(veto.sum()),scored=int((veto&scored).sum()),
            truly_harmful=int((veto&(always>incumbent)).sum()),truly_helpful=int((veto&(always<incumbent)).sum()),
            mse=acted.sum()/scored.sum(),relative_reduction=float(net/denominator),
            gross_harm_averted=float(rescued),net_harm_averted=float(net),
            realized_current_share=float(sum(g for g,v in zip(gain,veto,strict=True) if not v)/worst),
            minimum_prefix_margin=str(min(trajectory)),terminal_margin=str(trajectory[-1]))
    use = np.flatnonzero(resolved)
    e = epoch[use]
    # Keep all chronological constraints. Empty epochs have the preceding capacity.
    out["hindsight_relative_to_always"] = {}
    for num,den in SHARES:
        tag = str(100*num//den)
        robust_h = [Fraction(v) for v in t["h"+tag].iloc[use]]
        robust_c = [Fraction(v) for v in t["c"+tag].iloc[use]]
        actual_h = [gain[i]-Fraction(num,den)*oracle[i] for i in use]
        assert all(b>=a for a,b in zip(robust_h,actual_h,strict=True))
        robust = frontier(e,robust_h,robust_c,[profit[i] for i in use])
        complete = frontier(e,actual_h,[gain[i] for i in use],[profit[i] for i in use])
        out["hindsight_relative_to_always"][tag] = dict(
            robust=[float(v/denominator) for v in robust],realized=[float(v/denominator) for v in complete])
    ceiling = sum(max(Fraction(0),v) for v in profit)
    out["hindsight_unrestricted"] = float(ceiling/denominator)
    out["harmful_proposals"] = int((always>incumbent).sum())
    (RESULTS/f"switch_veto_{name}.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(name, out["compared_with"],out["hindsight_relative_to_always"]["90"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain",choices=DOMAINS)
    evaluate(parser.parse_args().domain)
