"""Pilot scalar acquisition by its expected change of the archive's worst-case MAE surplus."""
import argparse
from fractions import Fraction
import json

import numpy as np

from cutoff_audit import visible_choice
from decision_share import certificate, share_terms
from switch_veto import DOMAINS, RESULTS, exact_panel
from switch_veto_coverage import maximum_gain, sharp_share, terms, witness
from veto_panels import simulation_stream, weather_stream


TARGET = .10


def purchase(batch, cap, mode):
    menu = batch.hidden_f
    n,m,k = menu.shape
    rows = np.arange(n)
    error = abs(batch.free_f-batch.free_y[:,:,None])
    weather = batch.free_f.shape[1]==12
    q = batch.free_f.shape[1]+m
    p,priority,_,known = visible_choice(error,3 if weather else 1,q)
    spread = np.ptp(menu,axis=2)
    floors = np.stack([share_terms(line,j,TARGET) for line,j in zip(menu,p,strict=True)])
    g = known[rows,p,None]-known
    base = g[:,:,None]-TARGET*g[:,None,:]+floors.sum(1)
    # One scalar outcome equal to each issued forecast, with equal mass.
    d = abs(menu[:,:,:,None]-menu[:,:,None,:])
    distance_p = np.take_along_axis(d,p[:,None,None,None],axis=3)
    gains = distance_p-d
    changes = gains[:,:,:,:,None]-TARGET*gains[:,:,:,None,:]-floors[:,:,None,:,:]
    ordered = np.argsort(-spread,axis=1,kind="stable")
    ranks = np.argsort(-priority,kind="stable")
    paid = np.full((n,m),np.nan)
    def values(sel):
        after = base[sel,None,None]+changes[sel]
        return after.min(axis=-1).max(axis=-1).mean(axis=-1)-base[sel].min(2).max(1)[:,None]
    expected_site = gains.mean(axis=2)
    expected = g+expected_site.sum(axis=1)
    def average_value(sel):
        best_now = expected[sel].max(axis=1)
        after = expected[sel,None,None]+gains[sel]-expected_site[sel,:,None]
        return after.max(axis=-1).mean(axis=-1)-best_now[:,None]
    weights = average_value(rows) if mode=="bayes" else values(rows)
    next_rank = 0
    for _ in range(cap):
        if mode=="prior":
            while next_rank<n:
                i = ranks[next_rank]
                depth = np.isfinite(paid[i]).sum()
                if depth<m:
                    known_now = known[i]+np.nansum(abs(menu[i]-paid[i,:,None]),axis=0)
                    left = ordered[i,depth:]
                    if certificate(known_now,menu[i,left],p[i],"share")<0:
                        break
                next_rank += 1
            if next_rank==n:
                break
            site = ordered[i,depth]
        else:
            score = np.where(np.isfinite(paid),-np.inf,weights if mode in ("value","bayes") else spread)
            # The flat input order breaks numerical ties.
            i,site = np.unravel_index(np.argmax(score),score.shape)
        y = batch.read(i,site)
        paid[i,site] = y
        errs = abs(menu[i,site]-y)
        gain = errs[p[i]]-errs
        base[i] += gain[:,None]-TARGET*gain[None,:]-floors[i,site]
        if mode=="value":
            weights[i] = values([i])[0]
        if mode=="bayes":
            expected[i] += gain-expected_site[i,site]
            weights[i] = average_value([i])[0]
    # All policies take the most robust action for the same target in each window.
    return p,paid,base.min(2).argmax(1)


def pilot(name):
    batches,_ = weather_stream(False) if name=="weather" else simulation_stream(name,False)
    modes = ("value","bayes","spread","prior")
    upper = dict.fromkeys(modes,Fraction(0))
    selected = {key:[] for key in modes}
    future = dict.fromkeys(modes,0.)
    spent = dict.fromkeys(modes,0)
    offset = seen_future = 0
    for batch in batches:
        n,m,_ = batch.hidden_f.shape
        cap = m*((offset+n)//32-offset//32 if name=="weather" else 16)
        choices = {}
        for key in modes:
            p,paid,j = purchase(batch,cap,key)
            choices[key] = j
            spent[key] += int(np.isfinite(paid).sum())
            for i in range(n):
                panel = exact_panel(batch.free_f[i],batch.free_y[i],batch.hidden_f[i],paid[i])
                if j[i]==p[i]:
                    upper[key] += maximum_gain(panel,p[i])
                else:
                    selected[key].append(terms(panel,p[i],j[i]))
        _,_,reference = batch.project(np.full((n,m),np.nan))
        _,loss,_,ok = batch.score(reference)
        for key in modes:
            future[key] += np.nansum(loss[np.arange(n),choices[key]])
        seen_future += int(ok.sum())
        offset += n
    report = {}
    for key in modes:
        # A fixed-target action need not guarantee nonnegative gain on every window.
        # Check the aggregate zero-share certificate first.
        lower = sum(witness(item,Fraction(0))[0] for item in selected[key])
        if lower<0:
            share = None
        else:
            share = float(sharp_share(selected[key],upper[key])[0])
        report[key] = dict(windows=offset,scalar_spend=spent[key],terminal_share=share,
                           worst_gain_at_zero_share=float(lower),future_mse=future[key]/seen_future)
    (RESULTS/f"archive_acquisition_{name}_pilot.json").write_text(json.dumps(report,indent=2)+"\n")
    print(name,report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("domain",choices=DOMAINS)
    pilot(parser.parse_args().domain)
