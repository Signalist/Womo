"""Apply the locked HAPT predictor and channel-design frontier to an independent collection."""
import argparse
import gzip
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from imu_audit import audit,data,source,FIT
from packet_data import CONFIG,CACHE,read
from wake_stats import OUT

PILOT=OUT/"imu_transfer_lock.json"
SOURCE=CONFIG/"pamap_source.json"
PLACES=("hand","chest","ankle")


def predict(x,m):
    return (((x-m["mean"])/m["scale"])@np.asarray(m["coefficient"])+m["intercept"]).reshape(-1,2,3)


def fit():
    with source() as handle: x,r,idx,hashes=data(handle,"train")
    m=read(FIT)
    assert hashes==m["training_files"]
    d=predict(x,m)
    residual=r-.5*d
    weight=1/idx.groupby("subject").subject.transform("size").to_numpy()/idx.subject.nunique()
    flat=residual.reshape(-1,6)
    moment=flat.T@(weight[:,None]*flat)
    u,s,vh=np.linalg.svd(d,full_matrices=False)
    signs=np.sign(np.take_along_axis(vh,np.abs(vh).argmax(2)[:,:,None],axis=2)).squeeze(2)
    u=u*signs[:,None,:];vh=vh*signs[:,:,None]
    b=u.transpose(0,2,1)@residual@vh.transpose(0,2,1)
    vector=np.stack((b[:,0,0]-b[:,1,1],b[:,0,1]+b[:,1,0]),axis=1)
    cov=vector.T@((weight*s.prod(axis=1))[:,None]*vector)
    eig,vec=np.linalg.eigh(cov)
    encoded=json.dumps(dict(frame_direction=vec[:,0].tolist(),pilot_eigenvalues=eig.tolist(),
                    moment=moment.tolist(),forecast_sha256=hashlib.sha256(FIT.read_bytes()).hexdigest()),indent=2)+"\n"
    if PILOT.exists() and PILOT.read_text()!=encoded: raise ValueError("Transfer pilot changed")
    PILOT.write_text(encoded)


def dataset():
    from wake_fetch import install_asset
    root=CACHE/"pamap";root.mkdir(parents=True,exist_ok=True)
    meta=read(SOURCE)
    # Hash in blocks to avoid buffering the full archive when already installed.
    archive=root/"pamap.zip"
    if archive.exists():
        with archive.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==meta["sha256"]
    else: install_asset(dict(local="pamap.zip",**meta),root)
    with zipfile.ZipFile(archive) as outer:
        inners=[n for n in outer.namelist() if n.lower().endswith(".zip")]
        if not inners:return archive
        if len(inners)!=1:raise ValueError("Unexpected number of data archives")
        inner=root/"protocol-source.zip"
        if not inner.exists() or inner.stat().st_size!=outer.getinfo(inners[0]).file_size:
            with outer.open(inners[0]) as src,inner.with_suffix(".part").open("wb") as dst:shutil.copyfileobj(src,dst)
            inner.with_suffix(".part").replace(inner)
        return inner


def score(job):
    archive,name,subject=job
    with zipfile.ZipFile(archive) as z,z.open(name) as f:
        # timestamp; hand/chest/ankle temperature then high-range accelerometer.
        raw=np.loadtxt(f,usecols=(0,4,5,6,21,22,23,38,39,40))
    x=raw[::2]
    blocks=x[:len(x)//64*64].reshape(-1,64,10)
    clock=np.all(np.abs(np.diff(blocks[:,:48,0],axis=1)-.02)<=.002,axis=1)
    m=read(FIT);cohort=read(PILOT);moment=np.array(cohort["moment"])
    assert cohort["forecast_sha256"]==hashlib.sha256(FIT.read_bytes()).hexdigest()
    rows=[];coverage=[]
    for j,place in enumerate(PLACES):
        b=blocks[:,:,1+3*j:4+3*j]/9.80665
        ok=clock&np.isfinite(b[:,:32]).all(axis=(1,2))&np.isfinite(b[:,[35,47]]).all(axis=(1,2))
        keep=np.flatnonzero(ok);b=b[ok]
        coverage.append(dict(subject=subject,place=place,candidate=len(blocks),valid=len(b)))
        if len(b)==0: continue
        last=b[:,31];history=(b[:,16:32]-last[:,None]).reshape(len(b),48)
        d=predict(np.column_stack((history,last)),m)
        r=b[:,[35,47]]-last[:,None]-.5*d
        for i,(D,R) in enumerate(zip(d,r)):
            vals=audit(D,R,moment,cohort["frame_direction"],True)
            rows.extend(dict(subject=subject,place=place,block=int(keep[i]),**v) for v in vals)
    folder=CACHE/"pamap"/"scores";folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(folder/f"{subject}.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    return coverage


def execute():
    archive=dataset()
    with zipfile.ZipFile(archive) as z:
        names=sorted(n for n in z.namelist() if re.search(r"(?:^|/)Protocol/subject\d+\.dat$",n))
    assert len(names)==9
    subjects=[int(re.search(r"subject(\d+).dat",n).group(1)) for n in names]
    with ProcessPoolExecutor(3) as pool:
        groups=list(pool.map(score,zip([archive]*9,names,subjects)))
    pd.DataFrame([x for items in groups for x in items]).to_csv(OUT/"imu_transfer_coverage.csv",index=False)
    # Losses are local per-window; the review archive retains their sufficient
    # physical-subject means and counts, and source mode rebuilds every window.
    frames=[]
    for sub in subjects:
        d=pd.read_csv(CACHE/"pamap"/"scores"/f"{sub}.csv.gz")
        by=d.groupby(["subject","place","design"])
        frames.append(by[["mse","wrong","regret","gap","persistence","ridge"]].mean().join(by.size().rename("windows")).reset_index())
    pd.concat(frames,ignore_index=True).to_csv(OUT/"imu_transfer_subjects.csv",index=False)


def stats():
    d=pd.read_csv(OUT/"imu_transfer_subjects.csv")
    rng=np.random.default_rng(74059);out=[]
    ids=sorted(d.subject.unique());indices=rng.integers(len(ids),size=(60000,len(ids)))
    for panel in ("all",*PLACES):
        part=d if panel=="all" else d[d.place==panel]
        g=part.groupby(["subject","design"]).mean(numeric_only=True)
        risk=g.mse.unstack("design")
        assert list(risk.index)==ids and not risk.isna().any().any()
        dr=risk.to_numpy()[indices].mean(1)
        cols=list(risk.columns)
        ref=np.minimum(dr[:,cols.index("orthogonal")],dr[:,cols.index("oblique")])
        for k in cols:
            avg=g.xs(k,level="design").mean()
            lo,hi=np.quantile(np.sqrt(dr[:,cols.index(k)]/ref),[.025,.975])
            out.append(dict(panel=panel,design=k,rmse=np.sqrt(avg.mse),
                            relative=np.sqrt(avg.mse/min(risk.orthogonal.mean(),risk.oblique.mean())),
                            lower=lo,upper=hi,native_ratio=np.sqrt(avg.mse/risk.native_pilot.mean()),
                            wrong=avg.wrong,regret=avg.regret))
    out=pd.DataFrame(out);out.to_csv(OUT/"imu_transfer_summary.csv",index=False)
    print(out[out.panel=="all"].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("fit","test","stats"));mode=p.parse_args().mode
    if mode=="fit":fit()
    elif mode=="test":execute()
    else:stats()
