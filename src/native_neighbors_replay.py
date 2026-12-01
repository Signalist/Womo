"""Validate the paired guard by raw decoding and direct spectral bisection."""

import argparse
from datetime import datetime
import json

import numpy as np

from native_air import FIT as ORIGINAL, get_archive, station_bytes
from native_air_replay import independent_forecasts, records
from native_neighbors import anchors, evaluate_pair
from native_neighbors_air import FIT, OUT, PAIRS, laws
from native_menu import probabilities
from native_menu_replay import BASIS, MASKS
from native_slack_check import enumerate_errors


def exact(d,p,signal,moment):
    err=[]
    maps=[]
    for a in range(2):
        err.append(enumerate_errors(d[a],p[a])[0])
        source=slice(18*a,18*(a+1))
        target=slice(18*(1-a),18*(2-a))
        local=moment[source,source]
        ridge=1e-6*np.trace(local)/len(local)
        means=[]
        for ids in MASKS:
            B=moment[target,source][:,ids]
            matrix=np.zeros((18,18))
            matrix[:,ids]=B@np.linalg.inv(local[np.ix_(ids,ids)]+ridge*np.eye(len(ids)))
            means.append(matrix)
        maps.append(means)
    base,delta,prob=[],[],[]
    for m,n in np.ndindex((9,9)):
        b=np.concatenate((err[0][m],err[1][n]),axis=0)/2
        change=-np.concatenate((maps[0][m].T@err[1][n],maps[1][n].T@err[0][m]),axis=0)/2
        base.append(b)
        delta.append(change)
        prob.append(float(p[0,m]*p[1,n]))
    base,delta,prob=map(np.asarray,(base,delta,prob))
    cross=np.einsum("m,mij,ik,mkj->",prob,base,moment,delta)
    energy=np.einsum("m,mij,ik,mkj->",prob,delta,moment,delta)
    pilot=np.clip(-cross/energy,0,1) if energy else 0.
    weight=base+d.reshape(36,-1)[None]/2
    noise0=float(prob@np.sum(weight**2,axis=(1,2)))
    price=float(prob@np.sum(delta**2,axis=(1,2)))

    def spectral(step):
        linear=base+step*delta
        H=np.einsum("m,mic,mjc->ij",prob,linear,linear)
        return np.linalg.eigvalsh(H)[-1]

    t=spectral(0.)
    cap=t*1.01
    allowed=min(pilot,np.sqrt(.01*noise0/price)) if price else pilot
    if spectral(allowed)<=cap:
        step=allowed
    else:
        low,high=0.,allowed
        for _ in range(52):
            mid=(low+high)/2
            if spectral(mid)<=cap:
                low=mid
            else:
                high=mid
        step=low
    e0=(base.transpose(0,2,1) @ signal.ravel())
    e1=(delta.transpose(0,2,1) @ signal.ravel())
    scores=[e0,e0+step*e1,e0+pilot*e1]
    for current in scores:
        np.testing.assert_allclose(prob@current,0.,atol=1e-11)
    return np.asarray([prob@np.sum(x**2,axis=1) for x in scores]),step


def compare(d,p,r,m):
    direct,step=exact(d,p,r,m)
    calculated,_,used,*_=evaluate_pair(d,p,r,m,anchors(m))
    np.testing.assert_allclose(calculated,direct,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(used,step,rtol=1e-10,atol=1e-12)
    return float(np.max(np.abs(calculated-direct))),float(abs(used-step))


def synthetic():
    rng=np.random.default_rng(432249)
    results=[]
    for i in range(8):
        z=rng.normal(size=(300,36))
        z[:,18:]+= .6*z[:,:18]
        moment=z.T@z/len(z)
        d=rng.normal(size=(2,18,2))
        p=probabilities(d,moment[:18,:18])
        r=z[i].reshape(2,18)
        results.append(compare(d,p,r,moment))
    return {"synthetic_pairs":len(results),"evaluated_mask_pairs_per_case":81,
            "max_mse_discrepancy":float(np.max(results,axis=0)[0]),
            "max_guard_step_discrepancy":float(np.max(results,axis=0)[1])}


def replay():
    old,locked=json.loads(ORIGINAL.read_text()),json.loads(FIT.read_text())
    sources=station_bytes(get_archive())
    first=datetime(2015,3,1)
    pair=[]
    for site in PAIRS[0]:
        raw,t=records(sources[site],first)
        a,f=independent_forecasts(raw,t,old)
        pair.append({when:(yy,ff) for when,yy,ff in zip(t,a,f)})
    selected=sorted(set(pair[0])&set(pair[1]))[:12]
    assert len(selected)==12
    month=[]
    m=np.asarray(locked["moment"])
    for time in selected:
        first,second=(site[time] for site in pair)
        r=np.stack((first[0],second[0]))-np.stack((first[1][:,2],second[1][:,2]))-locked["center"]
        d=-np.stack((first[1],second[1]))@BASIS/9
        p=laws(d,m[:18,:18])
        month.append(compare(d,p,r,m))
    vals=np.max(month,axis=0).tolist()
    result={"synthetic":synthetic(),"checked_pair":PAIRS[0],"raw_windows":len(selected),
            "max_mse_discrepancy":vals[0],"max_guard_step_discrepancy":vals[1]}
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    (OUT/"native_neighbors_replay.json").write_text(text)
    print(text,end="")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("synthetic","replay"))
    if parser.parse_args().mode=="synthetic":
        print(json.dumps(synthetic(),indent=2))
    else:
        replay()
