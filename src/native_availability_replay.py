"""Check the metadata requirement and all four scores with direct calculations."""

import argparse
import csv
from datetime import datetime, timedelta
from io import StringIO
from math import comb
import json

import numpy as np
from scipy.optimize import linprog

from native_air import COLS, FIT as FORECAST, TEST, get_archive, station_bytes
from native_air_replay import independent_forecasts
from native_availability import FIT, FORMAT, OUT, decode
from native_exchange import optimize
from native_menu import probabilities
from native_menu_replay import BASIS, MASKS
from native_slack import geometry


def minimax_bias(d, budget):
    basis=np.asarray([[comb(k,i) for i in range(budget+1)] for k in range(d+1)])
    target=1/(1+np.arange(d+1))
    slack=-np.ones((d+1,1))
    optimum=linprog(np.r_[np.zeros(budget+1),1.],
                    A_ub=np.vstack((np.hstack((basis,slack)),np.hstack((-basis,slack)))),
                    b_ub=np.r_[target,-target],bounds=[(None,None)]*(budget+1)+[(0,None)],
                    method="highs")
    assert optimum.success
    return float(optimum.fun)


def controls():
    rows=[]
    for d in range(1,9):
        errors=[minimax_bias(d,budget) for budget in range(d+1)]
        bound=2.**(-d)/(1+d)
        assert errors[-1]<1e-10 and min(errors[:-1])>=bound-1e-10
        np.testing.assert_allclose(errors[-2],bound,atol=1e-10,rtol=0.)
        assert np.max(np.diff(errors))<1e-10
        rows.append({"optional_statuses":d,"optimal_bias_at_each_budget":errors,"sharp_d_minus_one":bound})
    return rows


def read(raw):
    data={}
    start=datetime(2016,3,1)
    end=start+timedelta(days=364)
    for row in csv.DictReader(StringIO(raw.decode("ascii"))):
        time=datetime(*(int(row[c]) for c in ("year","month","day","hour")))
        if start<=time<end:
            data[time]=np.array([float(row[c]) if row[c] not in ("NA","") else np.nan for c in COLS])
    out,starts=[],[]
    for episode in range(728):
        time=start+timedelta(hours=12*episode)
        block=np.stack([data.get(time+timedelta(hours=j),np.full(6,np.nan)) for j in range(12)])
        ok=np.isfinite(block)&(block>=0)
        if ok[:6].all() and 0<ok[6:9].sum()<18:
            out.append(np.where(ok,block,np.nan))
            starts.append(time)
        if len(out)>=12:
            break
    return np.stack(out),starts


def direct(dense,f,availability,lock,rates):
    M=np.asarray(lock["full"]["moments"]["covariance"])[:18,:18]
    a=f[:,2]+lock["full"]["moments"]["center"][:18]
    d=-f@BASIS/9
    p=probabilities(d[None],M)[0]
    _,r,c=geometry(d[None],p[None])
    q=optimize(p,r[0],c[0],M,.01)[0]
    anchor=np.array([BASIS.T@((a[k]-f[k])**2) for k in range(18)])
    valid=np.where(availability)[0]
    losses=np.zeros_like(anchor)
    for k in valid:
        losses[k]=BASIS.T@((dense[k]-f[k])**2)
    expectation=(losses[valid]/len(valid)).sum(axis=0)
    selected=[]
    prefix=rates[:,None]*anchor
    incl=[sum(p[j] for j,mask in enumerate(MASKS) if k in mask) for k in range(18)]
    for mask in MASKS:
        kept=sorted(set(valid)&set(mask))
        first=sum((anchor[k] for k in valid),start=np.zeros(2))
        for k in kept:
            first+=(losses[k]-anchor[k])/incl[k]
        numerator=prefix.sum(axis=0)
        for k in mask:
            numerator+=(losses[k]-prefix[k])/incl[k]
        m=sum(1/incl[k] for k in kept)
        selected.append((first/len(valid),numerator/len(valid),numerator/m if m else anchor.mean(axis=0)))
    err=np.array(selected)-expectation
    return [float(np.sum(law*np.sum(err[:,k]**2,axis=1))) for k,law in ((0,p),(0,q),(1,q),(2,q))]


def replay():
    old,lock=json.loads(FORECAST.read_text()),json.loads(FIT.read_text())
    bank=station_bytes(get_archive())
    rows=[]
    for site in TEST[:2]:
        raw,t=read(bank[site])
        dense,f=independent_forecasts(raw,t,old)
        mask=np.isfinite(dense)&(dense>=0)
        current,_=decode(dense,f,mask,old,lock)
        results=np.array([direct(y,forecast,ok,old,np.asarray(lock["rates"])) for y,forecast,ok in zip(dense,f,mask)])
        expected=current[[f"mse_{key}" for key in FORMAT]].to_numpy()
        np.testing.assert_allclose(expected,results,atol=1e-11,rtol=2e-7)
        rows.append({"site":site,"windows":len(t),"max_mse_discrepancy":float(np.max(np.abs(results-expected)))})
    payload=json.dumps({"raw_replay":rows,"boolean_controls":controls()},indent=2,allow_nan=False)+"\n"
    (OUT/"native_availability_replay.json").write_text(payload)
    print(payload,end="")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("controls","replay"))
    if parser.parse_args().mode=="controls":
        data=controls()
        print(json.dumps({"lp_cases":sum(len(row["optimal_bias_at_each_budget"]) for row in data),
                          "two_statuses_one_query":data[1]["optimal_bias_at_each_budget"][1]},indent=2))
    else:
        replay()
