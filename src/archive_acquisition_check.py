"""Verify sensor purchases against direct one-step evaluation and check matched forecast outcomes."""
import argparse
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json

import numpy as np
import pandas as pd

from archive_acquisition import TARGET, purchase
from archive_acquisition_test import MODES, heldout
from switch_veto import DOMAINS, RESULTS, exact_panel
from switch_veto_menu import check_breakpoints


def separation():
    s = Fraction(1,10)
    records = []
    for factor in (20,100,1000):
        delta = Fraction(1,factor)
        scenarios = list(product((-1,1),repeat=3))
        def optimal(cases):
            scores = [(-1+x+y,z*delta) for x,y,z in cases]
            values = []
            for a,b in product((0,1),repeat=2):
                gain = [1+a*v+b*w for v,w in scores]
                oracle = [1+max(0,v)+max(0,w) for v,w in scores]
                values.append((sum(gain)/len(gain),min(v-s*w for v,w in zip(gain,oracle)),
                               min(Fraction(v,w) for v,w in zip(gain,oracle))))
            return [max(col) for col in zip(*values)]
        start = optimal(scenarios)
        movements = []
        for coord in (0,2):
            after = [optimal([r for r in scenarios if r[coord]==z]) for z in (-1,1)]
            movements.append([(v+w)/2-u for u,v,w in zip(start,*after)])
        a,b = movements
        assert a[0]==0 and b[0]==delta/2
        assert a[1]==s/2 and b[1]==(1+s)*delta/2
        assert a[2]/b[2]==2/(3*delta*(1+delta))
        records.append(dict(delta=str(delta),expected_certificate_gain_ratio=str(a[2]/b[2])))
    return records


def direct_values(menu,visible,known,p,mode):
    """Enumerate each possible next answer and reevaluate every unread scalar at all breakpoints."""
    present = np.isfinite(known)
    def optimal(readings):
        observed = np.isfinite(readings)
        losses = visible + abs(menu[observed]-readings[observed,None]).sum(axis=0)
        gain = losses[p]-losses
        unseen = menu[~observed]
        err = abs(unseen[:,:,None]-unseen[:,None,:])
        raw = err[:,:,[p]]-err
        if mode=="bayes":
            return (gain+raw.mean(axis=1).sum(axis=0)).max()
        worst = (raw[:,:,:,None]-TARGET*raw[:,:,None,:]).min(axis=1).sum(axis=0)
        return (gain[:,None]-TARGET*gain[None,:]+worst).min(axis=1).max()
    before = optimal(known)
    values = np.full(len(menu),-np.inf)
    for pos in np.flatnonzero(~present):
        answers = []
        for y in menu[pos]:
            trial = known.copy()
            trial[pos] = y
            answers.append(optimal(trial))
        values[pos] = np.mean(answers)-before
    return values


def check_order(batch, cap, recorded, key):
    n,m,_ = batch.hidden_f.shape
    log = []
    def read(i,k):
        y = batch.read(i,k)
        log.append((i,k,y))
        return y
    p,paid,_ = purchase(replace(batch,read=read),cap,key)
    np.testing.assert_array_equal(np.isfinite(paid)@(1<<np.arange(m)),recorded)
    known = np.full_like(paid,np.nan)
    visible = abs(batch.free_f-batch.free_y[:,:,None]).sum(1)
    v = np.stack([direct_values(batch.hidden_f[i],visible[i],known[i],p[i],key) for i in range(n)])
    for i,k,y in log:
        assert np.isfinite(v[i,k]) and v.max()-v[i,k]<=1e-11*max(1.,abs(v.max()))
        known[i,k] = y
        v[i] = direct_values(batch.hidden_f[i],visible[i],known[i],p[i],key)
    return len(log)


def evaluate(name):
    t = pd.read_csv(RESULTS/f"archive_acquisition_{name}_test.csv.gz",float_precision="round_trip",
                    dtype={k:str for k in ("g0","g1","g2")})
    summary = json.loads((RESULTS/f"archive_acquisition_{name}.json").read_text())
    stream,_ = heldout(name)
    idx = 0
    ranks_checked = 0
    root = dict.fromkeys(MODES,Fraction(0))
    above = dict.fromkeys(MODES,Fraction(0))
    true_gain = dict.fromkeys(MODES,Fraction(0))
    true_oracle = Fraction(0)
    total_batches=summary["batches"]
    for batch_id,batch in enumerate(stream):
        n,m,_ = batch.hidden_f.shape
        rows = t.iloc[idx:idx+n]
        assert np.array_equal(rows.group,batch.group) and (rows.epoch==batch.epoch).all()
        budget=m*((idx+n)//32-idx//32 if name=="weather" else 16)
        if batch_id in (0,total_batches//2,total_batches-1):
            for key in ("value","bayes"):
                ranks_checked += check_order(batch,budget,rows[key+"_mask"].to_numpy(),key)
        truth = np.array([[batch.read(i,k) for k in range(m)] for i in range(n)])
        for key in MODES:
            masks = rows[key+"_mask"].to_numpy()
            chosen = rows[key+"_action"].to_numpy()
            original = rows.p.to_numpy()
            seen = (masks[:,None]&(1<<np.arange(m)))!=0
            assert seen.sum()<=budget
            paid = np.where(seen,truth,np.nan)
            panels=[exact_panel(batch.free_f[i],batch.free_y[i],batch.hidden_f[i],paid[i]) for i in range(n)]
            r=Fraction(summary["modes"][key]["exact"])
            root[key] += check_breakpoints(panels,original,r,chosen)
            above[key] += check_breakpoints(panels,original,r+Fraction(1,10**7),chosen)
            if key=="value":
                _,_,ref = batch.project(paid)
                _,future,ref_loss,valid = batch.score(ref)
                np.testing.assert_array_equal(valid,rows.scored)
                np.testing.assert_array_equal(future,rows[["future0","future1","future2"]].to_numpy())
                np.testing.assert_array_equal(ref_loss,rows.direct.to_numpy())
        gains=rows[["g0","g1","g2"]].map(Fraction).to_numpy()
        direct=(abs(batch.free_f-batch.free_y[:,:,None]).sum(1)+abs(batch.hidden_f-truth[:,:,None]).sum(1))
        expected=(direct[np.arange(n),rows.p][:,None]-direct)/(m+batch.free_f.shape[1])
        np.testing.assert_allclose(gains.astype(float),expected,atol=2e-14,rtol=1e-12)
        true_oracle+=sum(gains.max(1))
        for key in MODES:
            true_gain[key]+=sum(gains[np.arange(n),rows[key+"_action"].to_numpy()])
        idx+=n
    assert idx==len(t)
    for key in MODES:
        assert root[key]==0 and above[key]<0
        assert float(true_gain[key]/true_oracle)==summary["modes"][key]["realized"]
    return dict(independently_priced_actions=len(t)*len(MODES),verified_finite_archive_roots=5,
                queries_checked_by_direct_lookahead=ranks_checked,windows_with_recomputed_current_and_future_loss=idx)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("domain",choices=("theory",*DOMAINS))
    name=parser.parse_args().domain
    result=separation() if name=="theory" else evaluate(name)
    (RESULTS/f"archive_acquisition_{name}_check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(name,result,flush=True)
