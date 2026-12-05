"""Certify or bracket the best indivisible hindsight veto schedule on fixed paid transcripts."""
import argparse
from fractions import Fraction
from heapq import heappop, heappush
from itertools import accumulate
import json
from math import lcm

import numpy as np
import pandas as pd

from switch_veto import DOMAINS, RESULTS, SHARES


def solve(epoch, h, c, benefits, limit=4000):
    money = lcm(*(v.denominator for v in (*h,*c)))
    points = lcm(*(v.denominator for v in benefits))
    amounts = [0]*(max(epoch)+1)
    for t,v in zip(epoch,h,strict=True):
        amounts[t] += int(v*money)
    full = list(accumulate(amounts))
    relevant = sorted({t for t,price,b in zip(epoch,c,benefits) if b>0 and price>0 and price*money<=full[t]})
    times = {t:k for k,t in enumerate(relevant)}
    initial = [full[t] for t in relevant]
    fixed = sum(int(b*points) for price,b in zip(c,benefits) if b>0 and price==0)
    items = sorted(((times[t],int(price*money),int(b*points)) for t,price,b in zip(epoch,c,benefits)
                    if t in times and b>0 and 0<price*money<=full[t]),
                   key=lambda z:-Fraction(z[2],z[1]))
    best = fixed
    heap = []
    serial = nodes = 0

    def bound(mask, residual, gain):
        nonlocal best,serial
        cap = residual.copy()
        upper = lower = gain
        partial = None
        cut_value = -1
        kept = 0
        for i,(t,price,value) in enumerate(items):
            if (mask>>i)&1:
                continue
            taken = min(price,min(cap[t:]))
            if not taken:
                continue
            cap[t:] = [a-taken for a in cap[t:]]
            if taken==price:
                upper += value
                lower += value
                kept |= 1<<i
            else:
                # Rounding each fractional contribution up gives an integer upper bound.
                upper += (value*taken+price-1)//price
                score = value*min(taken,price-taken)//price
                if score>cut_value:
                    partial,cut_value = i,score
        if upper<=best:
            return
        if partial is None:
            best = max(best,lower)
            return
        cap = residual.copy()
        for i,(t,price,value) in enumerate(items):
            if (kept>>i)&1:
                cap[t:] = [a-price for a in cap[t:]]
        for i,(t,price,value) in enumerate(items):
            if ((mask|kept)>>i)&1:
                continue
            if min(cap[t:])>=price:
                cap[t:] = [a-price for a in cap[t:]]
                lower += value
        best = max(best,lower)
        if upper>best:
            serial += 1
            heappush(heap,(-upper,serial,partial,mask,residual,gain))

    bound(0,initial,fixed)
    while heap and -heap[0][0]>best and nodes<limit:
        _,_,i,mask,cap,gain = heappop(heap)
        nodes += 1
        mask |= 1<<i
        t,price,value = items[i]
        if min(cap[t:])>=price:
            paid = cap[:t]+[a-price for a in cap[t:]]
            bound(mask,paid,gain+value)
        bound(mask,cap,gain)
    upper = max(best,-heap[0][0]) if heap else best
    return Fraction(best,points),Fraction(upper,points),nodes


def evaluate(name):
    t = pd.read_csv(RESULTS/f"switch_veto_{name}_test.csv.gz",float_precision="round_trip",
                    dtype={k:str for k in ("gain","oracle","h90","c90","h75","c75","h50","c50")})
    losses = t[["future0","future1","future2"]].fillna(0).to_numpy()
    idx = np.arange(len(t))
    all_loss = [Fraction(v) for v in losses[idx,t.j]]
    total = sum(all_loss)
    use = np.flatnonzero(t.resolved)
    benefits = [all_loss[i]-Fraction(losses[i,t.p[i]]) for i in use]
    epoch = np.unique(t.epoch,return_inverse=True)[1][use].tolist()
    gain = [Fraction(v) for v in t.gain.iloc[use]]
    oracle = [Fraction(v) for v in t.oracle.iloc[use]]
    report = {}
    for num,den in SHARES:
        tag = str(100*num//den)
        report[tag] = {}
        for mode,h,c in (("robust",[Fraction(v) for v in t["h"+tag].iloc[use]],
                         [Fraction(v) for v in t["c"+tag].iloc[use]]),
                         ("realized",[u-Fraction(num,den)*v for u,v in zip(gain,oracle)],gain)):
            low,high,nodes = solve(epoch,h,c,benefits)
            report[tag][mode] = dict(relative_reduction=[float(v/total) for v in (low,high)],
                                     exact=low==high, profit_bracket=[str(low),str(high)],nodes=nodes)
    (RESULTS/f"switch_veto_{name}_integer.json").write_text(json.dumps(report,indent=2)+"\n")
    print(name,report["90"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain",choices=DOMAINS)
    evaluate(parser.parse_args().domain)
