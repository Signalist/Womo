"""Offer current observations and freeze the later forecast menu before scoring."""
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from decision_share import CONFIG, FIT, OLD, WEATHER_DATA, COLUMNS, fetch, forecast, restricted
from joint_decode_data import weather_panels


@dataclass
class Panels:
    free_f: np.ndarray
    free_y: np.ndarray
    hidden_f: np.ndarray
    read: object
    project: object
    score: object
    group: np.ndarray
    epoch: int


def weather_stream(test, *, manifest_name=None):
    WEATHER_DATA.mkdir(parents=True,exist_ok=True)
    fixed, old = [json.loads(p.read_text()) for p in (FIT,OLD)]
    moments = old["moments"]
    center = np.asarray(moments["center"])
    covariance = np.asarray(moments["covariance"])
    manifest = CONFIG/(manifest_name or ("veto_weather.json" if test else "decision_share_weather.json"))
    parts = []
    sources = []
    for entry in json.loads(manifest.read_text()):
        key = entry["key"]
        raw = fetch(key)
        assert sha256(raw.read_bytes()).hexdigest() == entry["sha256"]
        with gzip.open(raw,"rt",encoding="ascii") as f:
            valid = set(COLUMNS).issubset(f.readline().split())
        if not valid:
            sources.append(dict(station=key[1],eligible=0,scorable=0,reason="missing meteorological column"))
            continue
        rec, issue, scoreable = weather_panels(raw,*key,require_later=False)
        n = len(rec.features)
        sources.append(dict(station=key[1],eligible=n,scorable=int(scoreable.sum()),
                            reason="" if n else "no eligible current panel"))
        if n:
            f = np.stack((rec.persistence,forecast(restricted(rec),fixed["reduced_model"]),
                          forecast(rec,old["model"])),axis=2)
            hour = (issue.to_numpy(dtype="datetime64[h]").astype(int)+6)
            parts.append((f,rec.future,hour,scoreable,np.full(n,int(key[1]))))
    forecasts, targets, epoch, valid, station = [np.concatenate(v) for v in zip(*parts,strict=True)]
    def batches():
        for time in np.unique(epoch):
            ids = np.flatnonzero(time==epoch)
            f, z = forecasts[ids],targets[ids]
            def read(i,k,z=z):
                return z[i,12+k]
            def project(paid,f=f,z=z):
                observations = np.column_stack((z[:,:12],paid))
                mask = np.isfinite(observations)
                # Cache one small conditional linear system per observed-position pattern in this batch.
                patterns, code = np.unique(mask,return_inverse=True,axis=0)
                prior_ref = f[:,18:,2]+center[18:]
                means = []
                for public_only in (True,False):
                    ref = prior_ref.copy()
                    for index,pattern in enumerate(patterns):
                        keep = pattern.copy()
                        if public_only:
                            keep[12:] = False
                        seen = np.flatnonzero(keep)
                        rows = np.flatnonzero(code==index)
                        cross = covariance[np.ix_(seen,np.arange(18,27))]
                        update = np.linalg.solve(covariance[np.ix_(seen,seen)],cross)
                        residual = observations[np.ix_(rows,seen)]-f[rows[:,None],seen,2]-center[seen]
                        ref[rows] += residual@update
                    means.append(ref)
                surrogate = [((ref[:,:,None]-f[:,18:])**2).mean(1) for ref in means]
                return surrogate[0],surrogate[1],means[-1]
            def score(ref, ids=ids, f=f, z=z):
                q = z[:,18:].copy()
                q[~valid[ids]] = np.nan
                losses = ((q[:,:,None]-f[:,18:])**2).mean(axis=1)
                return z[:,12:18],losses,((ref-q)**2).mean(axis=1),valid[ids]
            yield Panels(f[:,:12],z[:,:12],f[:,12:18],read,project,score,station[ids],int(time))
    return batches(),sources


def simulation_stream(name,test, *, first=None, site_seed=None):
    from forecast_followthrough import CHOICE,FUTURE,cohort,issue,later_losses
    from forecast_assimilation import joint_filter
    from observer import Filter
    from world import N
    for fname,digest in json.loads((CONFIG/"forecast_followthrough_assets.json").read_text()).items():
        assert sha256(Path(fname).read_bytes()).hexdigest()==digest
    cfg = json.loads(Path("configs/selected.json").read_text())[name]
    idx = ("burgers","reaction").index(name)
    count = 2048
    first = (3830000 if test else 3820000) if first is None else first
    data = cohort(name,first,count)
    mask = data["mask"][:,1]
    hidden = ~mask.any(axis=1)
    rng = np.random.default_rng((919310 if test else 919300)+idx if site_seed is None else site_seed)
    sites = np.stack([rng.choice(np.flatnonzero(row),4,replace=False) for row in hidden])
    np.put_along_axis(hidden,sites,False,axis=1)
    common = np.where(mask[:,:CHOICE+1],data["noisy"][:,:CHOICE+1],0)
    batches = [issue(name,cfg,common[start:start+256],mask[start:start+256,:CHOICE+1],
                     data["a"][start:start+256,:FUTURE]) for start in range(0,count,256)]
    initial,future = [np.concatenate(v) for v in zip(*batches,strict=True)]
    def stream():
        for start in range(0,count,64):
            part = slice(start,start+64)
            rows = np.arange(64)[:,None]
            common_sites = np.where(mask[part,CHOICE])[1].reshape(64,4)
            f = initial[part,:,0].transpose(0,2,1).astype(float)
            z = data["noisy"][part,CHOICE].astype(float)
            extra, later = sites[part],future[part].astype(float)
            target_mask = hidden[part]
            plan = data["a"][part,CHOICE:FUTURE]
            def read(i,k,z=z,extra=extra):
                return z[i,extra[i,k]]
            def project(paid,part=part,extra=extra,later=later,plan=plan,target_mask=target_mask):
                # The filter needs only the batch size, common readings and executed commands.
                history = dict(x=range(len(later)), mask=data["mask"][part,:,:CHOICE+1],
                               a=data["a"][part,:CHOICE], noisy=common[part])
                observer = joint_filter(name,cfg,history)
                before = observer.forecast(plan)[-1]
                np.testing.assert_allclose(before,later[:,1],rtol=1e-11,atol=1e-12)
                after = before.copy()
                seen = np.isfinite(paid)
                for depth in range(1,5):
                    ids = np.flatnonzero(seen.sum(1)==depth)
                    if not len(ids):
                        continue
                    update = Filter(observer.phys,len(ids),"joint",**cfg["joint"])
                    update.x = observer.x[ids].copy()
                    update.p = observer.p[ids].copy()
                    locations = extra[ids][seen[ids]].reshape(len(ids),depth)
                    observed = paid[ids][seen[ids]].reshape(len(ids),depth)
                    layout = np.zeros((len(ids),N),bool)
                    inputs = np.zeros((len(ids),N))
                    np.put_along_axis(layout,locations,True,axis=1)
                    np.put_along_axis(inputs,locations,observed,axis=1)
                    update.update(inputs,layout,None)
                    after[ids] = update.forecast(plan[ids])[-1]
                return later_losses(before,target_mask,later),later_losses(after,target_mask,later),after
            def score(ref,part=part,z=z,rows=rows,extra=extra,target_mask=target_mask,later=later):
                truth = data["x"][part,FUTURE]
                return (z[rows,extra],later_losses(truth,target_mask,later),
                        later_losses(truth,target_mask,ref[:,None])[:,0],np.ones(64,bool))
            yield Panels(f[rows,common_sites],z[rows,common_sites],f[rows,extra],
                         read,project,score,data["ids"][part],start//64)
    return stream(),[]
