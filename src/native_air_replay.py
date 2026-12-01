"""Independently enumerate panel MSE and replay two pollutant audit batches."""

import argparse
import csv
from datetime import datetime, timedelta
from itertools import product
from io import StringIO
import json

import numpy as np
import pandas as pd

from native_air import COLS, FIT, METRICS, OUT, TABLE, TEST, get_archive, panel_risk, sha, station_bytes
from native_exchange import optimize
from native_menu import probabilities
from native_menu_replay import BASIS, MASKS, predict
from native_slack import LAW, ray
from native_slack_check import enumerate_errors


def finite_control():
    rng=np.random.default_rng(71543)
    p=rng.dirichlet(np.ones(9),size=3)
    err=rng.normal(size=(3,9,2))
    indices=np.asarray(list(product(range(9),repeat=3)))
    prob=p[np.arange(3),indices].prod(axis=1)
    estimate=err[np.arange(3),indices].mean(axis=1)
    exact=float(prob@(estimate**2).sum(axis=1))
    mse,bias,var,_=panel_risk(p,err,np.arange(3))
    np.testing.assert_allclose(exact,mse,atol=2e-15,rtol=0)
    assert bias>0 and var>0
    return {"enumerated_mask_sequences":len(indices),"absolute_mse_discrepancy":abs(exact-mse)}


def records(raw,first):
    data={}
    for row in csv.DictReader(StringIO(raw.decode("ascii"))):
        t=datetime(*(int(row[field]) for field in ("year","month","day","hour")))
        if first<=t<first+timedelta(days=28):
            try:
                values=np.array([float(row[field]) for field in COLS])
            except ValueError:
                continue
            if np.isfinite(values).all() and (values>=0).all():
                data[t]=values
    blocks,starts=[],[]
    for episode in range(56):
        t=first+timedelta(hours=12*episode)
        stamps=[t+timedelta(hours=i) for i in range(12)]
        if all(u in data for u in stamps):
            blocks.append([data[u] for u in stamps])
            starts.append(t)
    return np.asarray(blocks),starts


def independent_forecasts(raw, t, lock):
    data=(raw-lock["center"])/lock["scale"]
    past=data[:,5]
    last=np.column_stack((past,np.sin([2*np.pi*s.timetuple().tm_yday/365.25 for s in t]),
                          np.cos([2*np.pi*s.timetuple().tm_yday/365.25 for s in t]),
                          np.sin([2*np.pi*(s.hour+5)/24 for s in t]),
                          np.cos([2*np.pi*(s.hour+5)/24 for s in t])))
    full_features=np.column_stack((last,(data[:,:5]-past[:,None]).reshape(len(t),30)))
    past=np.asarray([np.r_[np.tile(v[:3],3),np.tile(v[3:],3)] for v in past])
    past=np.tile(past,(1,2))
    back=predict(full_features,past,lock["full"]["model"])
    reduced=predict(last,past,lock["reduced"]["reduced_model"])
    actual=np.asarray([np.r_[a[6:9,:3].ravel(),a[6:9,3:].ravel()] for a in data])
    return actual,np.stack((past,reduced,back),axis=-1)[:,:18]


def batch(raw,first,lock,ref):
    z,t=records(raw,first)
    truth,forecast=independent_forecasts(z,t,lock)
    assert len(t)==ref.windows
    moment=np.asarray(lock["full"]["moments"]["covariance"])[:18,:18]
    complete_covariance=np.asarray(lock["full"]["moments"]["covariance"])
    jitter=1e-6*np.trace(complete_covariance)/len(complete_covariance)
    a=forecast[:,:,2]+lock["full"]["moments"]["center"][:18]
    observed=truth-a
    coefficient=-forecast@BASIS/9
    p=probabilities(coefficient,moment)
    first_moment,second=[],[]
    for j,(d,draw) in enumerate(zip(coefficient,p)):
        err,h,_=enumerate_errors(d,draw)
        atoms=err@err.transpose(0,2,1)
        cross=np.einsum("km,mij->kij",LAW.reshape(4,9),atoms)[:,:9,9:]
        q,*_=optimize(draw,h,cross,moment,.01)
        r,*_=ray(draw,h,cross,moment,np.array([.01]))
        weights=np.vstack((draw,r,q,q))
        e=err.transpose(0,2,1)@observed[j]
        biased=[]
        true_loss=np.mean((truth[j,:,None]-forecast[j])**2,axis=0)
        for ids in MASKS:
            residual=moment[:,ids]@np.linalg.solve(moment[np.ix_(ids,ids)]+jitter*np.eye(len(ids)), observed[j,ids])
            reconstructed=a[j]+residual
            pseudo=np.mean((reconstructed[:,None]-forecast[j])**2,axis=0)
            biased.append((pseudo-true_loss)@BASIS)
        err=np.stack((e,e,e,np.asarray(biased)))
        first_moment.append((weights[:,:,None]*err).sum(axis=1))
        second.append((weights[:,:,None]*err**2).sum(axis=(1,2)))
    means,seconds=np.asarray(first_moment),np.asarray(second)
    # Cross-window terms follow from independent sampling. Compute them by
    # off-diagonal Gram sums instead of subtracting variances.
    squares=np.zeros(len(METRICS))
    for k in range(len(METRICS)):
        gram=means[:,k]@means[:,k].T
        np.fill_diagonal(gram,0.)
        squares[k]=(np.sum(seconds[:,k])+np.sum(gram))/len(z)**2
    expected=ref[[f"mse_{key}" for key in METRICS]].to_numpy(dtype=float)
    np.testing.assert_allclose(squares,expected,atol=1e-11,rtol=2e-6)
    return {"site":ref.site,"start":int(ref.start),"windows":len(z),
            "maximum_panel_mse_discrepancy":float(np.max(np.abs(squares-expected)))}


def run():
    lock=json.loads(FIT.read_text())
    payload=get_archive()
    assert sha(payload)==lock["archive_sha256"]
    bank=station_bytes(payload)
    table=pd.read_csv(TABLE,float_precision="round_trip")
    log=[]
    for name in TEST[:2]:
        raw=bank[name]
        assert sha(raw)==lock["member_sha256"][name]
        row=table[(table.width==28)&table.site.eq(name)&table.windows.gt(0)].iloc[0]
        first=datetime(2016,3,1)+timedelta(days=int(row.start))
        log.append(batch(raw,first,lock,row))
    result={"synthetic":finite_control(),"raw_panel_replay":log}
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    (OUT/"native_air_replay.json").write_text(text)
    print(text,end="")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("control","replay"))
    if parser.parse_args().mode=="control":
        print(json.dumps(finite_control(),indent=2))
    else:
        run()
