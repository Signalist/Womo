"""Reconstruct raw NOAA arrivals and enumerate possible hourly replies at the claimed stop."""
from datetime import datetime, timedelta, timezone
import gzip
from hashlib import sha256
from itertools import product
import json

import numpy as np
import pandas as pd

from forecast_suffix import OUT, ROOT


def station_hours(path, year):
    beginning=datetime(year,1,1,tzinfo=timezone.utc)
    length=(datetime(year+1,1,1,tzinfo=timezone.utc)-beginning).days*24
    hours=np.full((length,3),np.nan)
    stamp=np.full(length,np.nan)
    with gzip.open(path,"rt",encoding="ascii") as stream:
        header=stream.readline().split()
        if not set(("WSPD","PRES","ATMP")).issubset(header):
            return None,None
        cols=[header.index(v) for v in ("WSPD","PRES","ATMP")]
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            a=line.split()
            if int(a[0])!=year:
                continue
            time=datetime(*map(int,a[:5]),tzinfo=timezone.utc)
            minute=int((time-beginning).total_seconds())//60
            i=minute//60
            if np.isnan(stamp[i]) or minute>=stamp[i]:
                stamp[i]=minute
                hours[i]=[float(a[c]) if a[c]!="MM" else np.nan for c in cols]
    ok=((hours>=[0,850,-80])&(hours<=[100,1100,65])).all(axis=1)&(hours[:,0]!=99)
    gaps=np.diff(stamp.reshape(-1,12),axis=1)
    ok=ok.reshape(-1,12)
    ok[:,1:]&=(gaps>=30)&(gaps<=90)
    return ((hours-[8,1013,15])/[5,8,4]).reshape(-1,12,3),ok


def forecasts(x,issue,models):
    anchor=x[2]
    clock=2*np.pi*np.array([issue.hour/24,(issue.timetuple().tm_yday-1)/365.25])
    feats=np.r_[anchor,(x[:2]-anchor).ravel(),np.sin(clock),np.cos(clock)]
    output=[np.tile(anchor,9)]
    for features,m in zip((feats[[0,1,2,9,10,11,12]],feats),models,strict=True):
        v=(features-m["feature_mean"])/m["feature_std"]
        output.append(np.tile(anchor,9)+m["intercept"]+v@np.array(m["slope"]))
    return np.stack(output,axis=-1)


def terms(z,model,p):
    loss=abs(z[...,None]-model)
    g=loss[..., [p]]-loss
    return 10*g[..., :,None]-g[...,None,:]


def catalog(model,p):
    atoms=np.stack([terms(model[:,k],model,p) for k in range(3)],axis=1)
    vertices=np.array(list(product(range(3),repeat=3)))
    outcomes=atoms[np.arange(3),vertices].sum(axis=1)
    missing=atoms.min(axis=1).sum(axis=0)
    return np.concatenate((outcomes,missing[None]))


def possible(state,remaining):
    values=state[None]
    for unit in remaining:
        values=(values[:,None]+unit).reshape(-1,3,3)
    return np.unique(values.min(axis=-1).argmax(axis=-1))


def fast_stop(state,remaining):
    fixed=state+sum((v[0] for v in remaining),start=np.zeros((3,3),dtype=np.int64))
    j=int(fixed.min(axis=1).argmax())
    for a in range(3):
        if a==j:
            continue
        for ell in range(3):
            upper=state[a]-state[j,ell]
            for v in remaining:
                upper=upper+(v[:,a,:]-v[:,j,ell,None]).max(axis=0)
            if upper.min()>0 or (upper.min()==0 and a<j):
                return False
    return True


def exact_online(state,books,read):
    # The three-model, three-field native catalogue has 27 integer forecast replies plus missing.
    # Check the possible reference decision before releasing the next packet.
    for depth in range(len(books)+1):
        left=books[depth:]
        coherent=state+sum((u[[0,13,26,27]] for u in left),start=np.zeros((4,3,3),dtype=np.int64))
        labels=coherent.min(axis=-1).argmax(axis=-1)
        if np.all(labels==labels[0]) and (fast_stop(state,left) or len(possible(state,left))==1):
            return depth,int(labels[0])
        state=state+read(depth)
    raise AssertionError("Fully observed reference is determinate")


def direct(reference,target,available,depth,lock):
    pred=reference[:,2]
    mean=np.array(lock["center"]);cov=np.array(lock["covariance"])
    keep=np.zeros(6,bool);keep[:2]=True;keep[2:2+depth]=available[:depth]
    ids=np.flatnonzero(np.repeat(keep,3))
    weights=np.linalg.solve(cov[np.ix_(ids,ids)],cov[np.ix_(ids,np.arange(18,27))])
    return pred[18:]+mean[18:]+(target.ravel()[ids]-pred[ids]-mean[ids])@weights


def summary(stations):
    # Whole-station paired bootstrap, conditional on this finite set of included stations.
    a=np.asarray(stations)
    pooled=a.sum(axis=0)
    boot=np.random.default_rng(701209).integers(len(a),size=(20000,len(a)))
    samples=a[boot].sum(axis=1)
    def reduction(i,j):
        r=1-samples[:,i]/samples[:,j]
        return dict(estimate=float(1-pooled[i]/pooled[j]),
                    station_bootstrap_95=np.quantile(r,[.025,.975]).tolist(),
                    stations_improving=int(np.sum(a[:,i]<a[:,j])))
    return dict(stations=len(a),direct_common_future_mse=pooled[11]/pooled[7],
                direct_all_future_mse=pooled[12]/pooled[7],
                direct_reading_reduction_vs_common=reduction(6,11),
                direct_reading_reduction_vs_all=reduction(6,12),cost_saving=reduction(0,1),current_vs_cancel=reduction(2,3),
                future_vs_cancel=reduction(4,5),future_vs_direct_same_reads=reduction(4,6),
                direct_future_mse=pooled[6]/pooled[7],fixed_future_mse=(pooled[8:11]/pooled[7]).tolist(),
                selection_future_mse=pooled[4]/pooled[7])


def check():
    manifest=json.loads((ROOT/"configs/icml/suffix_weather.json").read_text())
    model=json.loads((ROOT/"configs/icml/joint_decode_weather_lock.json").read_text())
    reduced=json.loads((ROOT/"configs/icml/native_menu_fit.json").read_text())
    frame=pd.read_csv(OUT/"forecast_suffix_weather.csv.gz",dtype={"record":str,"fixed":str})
    station_stats=[]
    verified=minimum=full=missing=separate_total=online_total=0
    for row in manifest:
        _,station,year=row["key"]
        file=ROOT/"data/packet_value/ndbc"/f"{station}h{year}.txt.gz"
        assert sha256(file.read_bytes()).hexdigest()==row["sha256"]
        x,ok=station_hours(file,year)
        sub=frame[frame.record==station]
        if x is None:
            assert sub.empty
            continue
        ids=np.flatnonzero(ok[:,:5].all(axis=1))
        assert len(ids)==len(sub)
        if not len(ids):
            continue
        stat=np.zeros(13)
        for i,r in zip(ids,sub.itertuples(),strict=True):
            issue=datetime(year,1,1,tzinfo=timezone.utc)+timedelta(hours=int(12*i)+2)
            assert r.start==issue.isoformat()
            f=forecasts(x[i],issue,(reduced["reduced_model"],model["model"]))
            m=np.rint(1e6*f[:18]).astype(np.int64).reshape(6,3,3)
            target=x[i,3:9]
            t=np.rint(target[:2]*1e6).astype(np.int64)
            p=int(abs(t[...,None]-m[:2]).sum(axis=(0,1)).argmin())
            book=[catalog(u,p) for u in m[2:5]]
            state=terms(t,m[:2],p).sum(axis=(0,1))+catalog(m[5],p)[-1]
            def read(b):
                if ok[i,5+b]:
                    return terms(np.rint(1e6*target[b+2]).astype(np.int64),m[2+b],p).sum(axis=0)
                return book[b][-1]
            online_depth,online_action=exact_online(state,book,read)
            online_total+=online_depth
            assert online_depth==r.lower and online_action==r.action
            path=[state]
            for b in range(3):
                path.append(path[-1]+read(b))
            separate_depth=None
            for d in range(4):
                fixed=path[d]+sum((u[-1] for u in book[d:]),start=np.zeros((3,3),dtype=np.int64))
                low=fixed.min(axis=-1)
                j=int(low.argmax())
                assert j==int(r.fixed[d])
                idx=np.arange(3)
                high=(path[d]+sum((u[[0,13,26]] for u in book[d:]),start=np.zeros((3,3,3),dtype=np.int64)))[idx,idx].min(axis=1)
                if separate_depth is None and all(high[a]<low[j] or (high[a]==low[j] and a>j)
                                                 for a in range(3) if a!=j):
                    separate_depth=d
            assert separate_depth is not None and separate_depth>=r.paid
            separate_total+=separate_depth
            assert r.action==int(path[-1].min(axis=-1).argmax())
            assert next(d for d in range(4) if fast_stop(path[d],book[d:]))==r.paid
            assert r.lower==r.upper and r.lower<=r.paid
            # Check the exact earliest prefix with EVERY completion; both facts propagate to the rest of the path.
            assert possible(path[r.lower],book[r.lower:]).tolist()==[r.action]
            if r.lower:
                assert len(possible(path[r.lower-1],book[r.lower-1:]))>1
            nc=int((~ok[i,5:8]).sum());assert nc==r.missing_scheduled
            stat[:2]+=(r.paid,3)
            if ok[i,3:9].all():
                mae=abs(np.rint(target*1e6).astype(np.int64)[...,None]-m).mean(axis=(0,1))/1e6
                np.testing.assert_allclose(mae,[r.mae0,r.mae1,r.mae2],atol=2e-12,rtol=0)
                stat[2:4]+=(mae[r.action],mae[int(r.fixed[0])])
            else:
                assert np.isnan(r.mae0)
            if ok[i,9:12].all():
                y=x[i,9:12].ravel()
                mse=np.square(f[18:]-y[:,None]).mean(axis=0)
                np.testing.assert_allclose(mse,[r.mse0,r.mse1,r.mse2],atol=2e-12,rtol=0)
                update=direct(f,target,ok[i,5:8],r.paid,model["moments"])
                stat[4:8]+=(mse[r.action],mse[int(r.fixed[0])],np.mean((y-update)**2),1)
                stat[8:11]+=mse
                for field,depth in ((11,0),(12,3)):
                    estimate=direct(f,target,ok[i,5:8],depth,model["moments"])
                    stat[field]+=np.mean((y-estimate)**2)
            else:
                assert np.isnan(r.mse0)
            verified+=1;minimum+=r.lower;full+=r.paid;missing+=nc
        station_stats.append(stat)
    result=dict(verified=verified,exact_online_units=online_total,separate_bound_units=separate_total,minimum_purchases=minimum,policy_purchases=full,unavailable=missing,
                comparisons=summary(station_stats))
    (OUT/"forecast_suffix_weather_check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    check()
