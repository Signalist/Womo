"""Subject-disjoint verification of three-component acceleration forecasts from two scalar transmissions."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

from packet_data import CONFIG,CACHE,read
from wake_fetch import install_asset
from wake_stats import OUT

META=CONFIG/"hapt_source.json"
FIT=OUT/"imu_pilot.json"


def source():
    m=read(META)
    install_asset(dict(local="hapt.zip",**m),CACHE/"hapt")
    return zipfile.ZipFile(CACHE/"hapt/hapt.zip")


def data(z,stage):
    train=set(np.loadtxt(z.open("Train/subject_id_train.txt"),dtype=int))
    test=set(np.loadtxt(z.open("Test/subject_id_test.txt"),dtype=int))
    assert len(train)==21 and len(test)==9 and not train&test
    subjects=train if stage=="train" else test
    xs=[];ys=[];ids=[];hashes={}
    for f in sorted(z.namelist()):
        match=re.fullmatch(r"RawData/acc_exp(\d+)_user(\d+)\.txt",f)
        if not match: continue
        exp,sub=map(int,match.groups())
        if sub not in subjects: continue
        raw=z.read(f)
        hashes[f]=hashlib.sha256(raw).hexdigest()
        a=np.loadtxt(io.BytesIO(raw))
        assert a.shape[1]==3 and np.isfinite(a).all()
        clips=a[:len(a)//64*64].reshape(-1,64,3)
        last=clips[:,31,:]
        history=(clips[:,16:32]-last[:,None]).reshape(len(last),-1)
        xs.append(np.column_stack((history,last)))
        ys.append(clips[:,[35,47]]-last[:,None])
        ids.extend((sub,exp,64*i) for i in range(len(last)))
    assert {i[0] for i in ids}==subjects
    return np.concatenate(xs),np.concatenate(ys),pd.DataFrame(ids,columns=["subject","experiment","start"]),hashes


def fit():
    with source() as z: x,r,ids,hashes=data(z,"train")
    weight=1/ids.groupby("subject").subject.transform("size").to_numpy()/ids.subject.nunique()
    mean=weight@x
    scale=np.sqrt(weight@(x-mean)**2)
    scale[scale<1e-12]=1
    x=(x-mean)/scale
    y=r.reshape(len(x),6)
    intercept=weight@y
    reg=.001*np.eye(x.shape[1])
    coeff=np.linalg.solve(x.T@(x*weight[:,None])+reg,x.T@((y-intercept)*weight[:,None]))
    cov=y.T@(y*weight[:,None])
    params=dict(archive_sha256=read(META)["sha256"],training_files=hashes,training_windows=len(x),
                mean=mean.tolist(),scale=scale.tolist(),intercept=intercept.tolist(),
                coefficient=coeff.tolist(),second_moment=cov.tolist())
    encoded=json.dumps(params,sort_keys=True,indent=2)+"\n"
    if FIT.exists() and FIT.read_text()!=encoded:raise ValueError("Training lock changed")
    FIT.write_text(encoded)


def line_atoms(s,h):
    # In the singular frame, intersect diag(s)+t H with det=0.
    drift=(s[1]-s[0])*h[0]
    gap=np.hypot(drift,2*np.sqrt(s.prod()))
    pos=.5*(gap+drift);neg=-.5*(gap-drift)
    # Stabilize the root that would otherwise subtract nearly equal quantities.
    if drift<0: pos=-s.prod()/neg
    if drift>0: neg=-s.prod()/pos
    prob=-neg/(pos-neg)
    branches=[]
    H=np.array([[h[0],h[1]],[h[1],-h[0]]])
    for t,p in ((pos,prob),(neg,1-prob)):
        _,vectors=np.linalg.eigh(np.diag(s)+t*H)
        branches.append((p,vectors[:,-1]))
    return branches


def normalized(weights):
    w=np.sqrt(np.maximum(weights,0.))
    return w/w.sum() if w.sum()>0 else np.full(len(w),1/len(w))


def audit(d,r,moment,shared_direction=None,midpoint=False):
    u,s,vh=np.linalg.svd(d,full_matrices=False)
    if shared_direction is not None:
        signs=np.sign(vh[np.arange(2),np.argmax(np.abs(vh),axis=1)])
        u=u*signs;vh=vh*signs[:,None]
    total=s.sum()
    v=vh.T
    native=[]
    for t in range(2):
        terms=[]
        for j in range(3):
            basis=np.zeros((2,3));basis[t,j]=d[t,j]
            terms.append(basis.ravel())
        native.append(terms)
    native=np.array(native)
    def weighted(terms):
        return normalized(np.einsum("ji,ik,jk->j",terms,moment,terms))
    def native_measure(p,term):
        return [(p0,float((r.ravel()@a)/p0)) for p0,a in zip(p,term) if p0>0]
    full_terms=native.sum(axis=0)
    options={
        "native_uniform":native_measure(np.full(3,1/3),full_terms),
        "native_pilot":native_measure(weighted(full_terms),full_terms)
    }
    tchoices=[native_measure(weighted(terms),terms) for terms in native]
    options["varying_native"]=[(p*q,a+b) for p,a in tchoices[0] for q,b in tchoices[1]]
    expected=np.sum(d*r)
    options["aligned"]=[(1.,expected)]
    def measure(branches):
        obs=[]
        for prob,b in branches:
            if prob<=0: continue
            axis=v@b
            received=r@axis
            obs.append((prob,float(total*((u@b)@received))))
        return obs
    if s[1]==0:
        for key in ("orthogonal","oblique","three","pilot_guarded","pilot"):
            options[key]=measure([(1.,np.array([1.,0.]))])
    else:
        h=np.array([1.,0.]);v2=np.array([0.,1.])
        options["orthogonal"]=measure(line_atoms(s,h))
        options["oblique"]=measure(line_atoms(s,v2))
        p0=s[0]/(s[0]+2*s[1]);c=np.sqrt(s[0]/(2*total));b=np.sqrt(1-c*c)
        options["three"]=measure([(p0,h),((1-p0)/2,np.array([c,b])),((1-p0)/2,np.array([c,-b]))])
        profiles=np.stack(((u@np.diag([1,-1])@vh).ravel(),(u@np.array([[0,1],[1,0]])@vh).ravel()))
        cov=profiles@moment@profiles.T
        _,eig=np.linalg.eigh(cov)
        for key,kappa in (("pilot_guarded",1.5),("pilot",2.)):
            mixed=[]
            for j,w in enumerate((kappa/2,1-kappa/2)):
                mixed.extend((w*p,b) for p,b in line_atoms(s,eig[:,j]))
            options[key]=measure(mixed)
        if shared_direction is not None:
            h=np.asarray(shared_direction);orth=np.array([-h[1],h[0]])
            for key,kappa in (("shared_guarded",1.5),("shared_pilot",2.)):
                branches=[]
                for axis,w in ((h,kappa/2),(orth,1-kappa/2)):
                    branches.extend((w*p,b) for p,b in line_atoms(s,axis))
                options[key]=measure(branches)
    if s[1]==0 and shared_direction is not None:
        for key in ("shared_guarded","shared_pilot"): options[key]=options["three"]
    offset=0. if midpoint else -np.mean(d*d)
    actual=r+.5*d if midpoint else r
    truth=offset+expected/3
    results=[]
    for key,values in options.items():
        probs,readings=np.asarray(values).T
        estimates=offset+readings/3
        np.testing.assert_allclose(probs.sum(),1.,atol=3e-13)
        np.testing.assert_allclose(probs@estimates,truth,rtol=1e-8,atol=1e-14)
        wrong=(estimates>0)!=(truth>0)
        results.append(dict(design=key,mse=probs@((estimates-truth)**2),wrong=probs@wrong,
                            regret=(probs@wrong)*abs(truth),gap=truth,second_singular=s[1],
                            worst_three=s.prod()/9,persistence=np.mean(actual*actual),ridge=np.mean((actual-d)**2)))
    return results


def test():
    m=read(FIT)
    assert m["archive_sha256"]==read(META)["sha256"]
    with source() as z: x,y,idx,hashes=data(z,"test")
    assert not set(hashes)&set(m["training_files"])
    d=(((x-m["mean"])/m["scale"])@np.asarray(m["coefficient"])+m["intercept"]).reshape(-1,2,3)
    moment=np.array(m["second_moment"])
    stats=[]
    for i,(D,R) in enumerate(zip(d,y)):
        rows=audit(D,R,moment)
        item=idx.iloc[i].to_dict()
        stats.extend(dict(**item,**a) for a in rows)
    pd.DataFrame(stats).to_csv(OUT/"imu_raw.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (OUT/"imu_test_sources.json").write_text(json.dumps(hashes,sort_keys=True,indent=2)+"\n")


def stats():
    d=pd.read_csv(OUT/"imu_raw.csv.gz")
    groups=d.groupby(["subject","design"])[["mse","regret","wrong","gap","persistence","ridge"]].mean()
    groups.to_csv(OUT/"imu_subjects.csv")
    risk=groups.mse.unstack("design")
    rng=np.random.default_rng(74058)
    indices=rng.integers(len(risk),size=(60000,len(risk)))
    rows=[]
    for label in risk.columns:
        ratio=np.sqrt(risk[label].to_numpy()[indices].mean(1)/risk.native_pilot.to_numpy()[indices].mean(1))
        lo,hi=np.quantile(ratio,[.025,.975])
        g=groups.xs(label,level="design").mean()
        rows.append(dict(design=label,rmse=np.sqrt(g.mse),relative=np.sqrt(g.mse/risk.native_pilot.mean()),
                         lower=lo,upper=hi,wrong=g.wrong,regret=g.regret,subjects=len(risk),windows=len(d[d.design==label])))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/"imu_summary.csv",index=False)
    print(out.to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("fit","test","stats"))
    mode=p.parse_args().stage
    if mode=="fit": fit()
    elif mode=="test": test()
    else: stats()
