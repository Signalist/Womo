"""Test a fixed-direction biased minimax score on a new chest-accelerometer cohort."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from channel_spectrum import finite_atoms, lifted, rank_two_biased
from sensor_transfer import FIT, PILOT, predict
from wake_stats import OUT

DATA = Path("data/packet_value/mhealth/source.zip")
URL = "https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip"
SOURCE_HASH = "16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0"
RULES = ("biased","unbiased","balanced","leading","shrink")


def source():
    if not DATA.exists():
        import requests
        DATA.parent.mkdir(parents=True,exist_ok=True)
        temp = DATA.with_suffix(".part")
        with requests.get(URL,stream=True,timeout=(30,120)) as r, temp.open("wb") as f:
            r.raise_for_status()
            for chunk in r.iter_content(2**20):
                f.write(chunk)
        with temp.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != SOURCE_HASH:
                raise ValueError("Changed MHEALTH source")
        temp.replace(DATA)
    with DATA.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != SOURCE_HASH:
            raise ValueError("MHEALTH source checksum failed")
    return zipfile.ZipFile(DATA)


def scalar_shrink(s):
    # Isotropic curvature on symmetric traceless matrices; remaining term is the squared mean error.
    p,q = s.T
    def risk(alpha):
        trace = (p+q)*(1-alpha)/np.sqrt(2)
        difference = (p-q)*(1-alpha)/np.sqrt(2)
        var = p*q*alpha**2
        a,b,c = trace**2,trace*difference,difference**2+var
        return .5*(a+c+np.hypot(a-c,2*b))
    lo,hi = np.zeros(len(s)),np.ones(len(s))
    for _ in range(80):
        left,right = (2*lo+hi)/3,(lo+2*hi)/3
        use_left = risk(left)<=risk(right)
        lo,hi = np.where(use_left,lo,left),np.where(use_left,right,hi)
    return (lo+hi)/2


def windows():
    model=json.loads(FIT.read_text());pilot=json.loads(PILOT.read_text())
    lock_hashes={FIT:"51d66cf82c068ce20a21646f6bc1faf157fb7ad4723c6ec78aa918c6702abb9b",
                 PILOT:"27b4136ed267d0f0b5faf6489c50cc325dfaaf1dce88d4d8af43464b5ef63828"}
    for path,value in lock_hashes.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=value:
            raise ValueError("Changed forecast/pilot lock")
    moment=np.asarray(pilot["moment"])
    all_rows=[]
    with source() as archive:
        for subject in range(1,11):
            with archive.open(f"MHEALTHDATASET/mHealth_subject{subject}.log") as f:
                signal=np.loadtxt(f,usecols=(0,1,2))/9.80665
            blocks=signal[:len(signal)//64*64].reshape(-1,64,3)
            ok=np.isfinite(blocks[:,:32]).all((1,2)) & np.isfinite(blocks[:,[35,47]]).all((1,2))
            blocks=blocks[ok]
            last=blocks[:,31,None]
            x=np.column_stack(((blocks[:,16:32]-last).reshape(len(blocks),-1),last[:,0]))
            delta=predict(x,model)
            residual=blocks[:,[35,47]]-last-.5*delta
            u,s,vh=np.linalg.svd(delta,full_matrices=False)
            j=u.transpose(0,2,1)@residual@vh.transpose(0,2,1)
            shrink=scalar_shrink(s)
            for idx,start in enumerate(64*np.flatnonzero(ok)):
                rot=j[idx]; spec=s[idx]
                _,law=rank_two_biased(spec)
                pu,unbiased=finite_atoms(*lifted(spec))
                options=[finite_atoms(*law), (pu,unbiased),finite_atoms(np.ones(1),spec[None]),
                         (np.ones(1),np.diag([spec[0],0.])[None]),(pu,shrink[idx]*unbiased)]
                gap=np.sum(spec*rot.diagonal())/3
                row=dict(subject=subject,start=start,p=spec[0],q=spec[1],j00=rot[0,0],j01=rot[0,1],
                         j10=rot[1,0],j11=rot[1,1],alpha=shrink[idx],gap=gap)
                risks=[]
                for name,(prob,atoms) in zip(RULES,options):
                    err=atoms-np.diag(spec)
                    errors=np.einsum("nij,ij->n",err,rot)/3
                    ambient=(u[idx]@err@vh[idx]).reshape(len(err),-1)
                    risks.append(prob@np.einsum("ni,ni->n",ambient@moment,ambient))
                    wrong=float(prob@((gap+errors>0)!=(gap>0)))
                    row.update({name+"_mse":prob@errors**2,name+"_bias":prob@errors,
                                name+"_wrong":wrong,name+"_regret":wrong*abs(gap)})
                row["pilot"]=RULES[np.argmin(risks)]
                all_rows.append(row)
    pd.DataFrame(all_rows).to_csv(OUT/"bias_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})


def stats():
    df=pd.read_csv(OUT/"bias_windows.csv.gz")
    for suffix in ("mse","bias","wrong","regret"):
        values=df[[r+"_"+suffix for r in RULES]].to_numpy()
        df["pilot_"+suffix]=values[np.arange(len(df)),df.pilot.map({k:i for i,k in enumerate(RULES)})]
    cols=[r+"_"+k for r in (*RULES,"pilot") for k in ("mse","bias","wrong","regret")]
    subjects=df.groupby("subject")[cols].mean()
    subjects.insert(0,"windows",df.groupby("subject").size())
    subjects.to_csv(OUT/"bias_subjects.csv")
    bootstrap=np.random.default_rng(72391).integers(len(subjects),size=(20000,len(subjects)))
    denom=subjects.unbiased_mse.to_numpy()
    rows=[]
    for rule in (*RULES,"pilot"):
        mse=subjects[rule+"_mse"].to_numpy()
        interval=np.quantile(np.sqrt(mse[bootstrap].mean(1)/denom[bootstrap].mean(1)),[.025,.975])
        rows.append(dict(rule=rule,rmse=np.sqrt(mse.mean()),ratio=np.sqrt(mse.mean()/denom.mean()),
                    lo=interval[0],hi=interval[1],bias=subjects[rule+"_bias"].mean(),
                    wrong=subjects[rule+"_wrong"].mean(),regret=subjects[rule+"_regret"].mean()))
    table=pd.DataFrame(rows);table.to_csv(OUT/"bias_summary.csv",index=False)
    print(len(df),"windows;",len(subjects),"participants");print(table.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("raw","stats"))
    if parser.parse_args().stage=="raw":
        windows()
    else:
        stats()
