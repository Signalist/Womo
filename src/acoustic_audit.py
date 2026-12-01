"""Verify Cartesian forecast scores using only one of four recorded acoustic beams."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.io import loadmat


OUT = Path("results/icml")
SOURCE = Path("configs/icml/acoustic_source.json")
LEADS = np.array([1, 2, 4, 8, 12, 16, 20, 24])
ORIGINS = np.array([[.01, .96, .988], [0., 0., .988], [0., -.96, .988], [0., 0., .248]])
FOCUS = np.array([4.421, .012, .988])
Q = FOCUS - ORIGINS
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
W = np.linalg.pinv(Q)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(path, values):
    encoded = json.dumps(values, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if path.exists() and path.read_text() != encoded:
        raise ValueError(f"Changed sealed values at {path}")
    path.write_text(encoded)


def partition(stage):
    meta = json.loads(SOURCE.read_text())
    path = Path("data/packet_value/acoustic/Example_Beam_data_sync.mat")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        result = requests.get(meta["url"], timeout=90)
        result.raise_for_status()
        if hashlib.sha256(result.content).hexdigest() != meta["sha256"]:
            raise ValueError("Acoustic source digest mismatch")
        path.write_bytes(result.content)
    if digest(path) != meta["sha256"]:
        raise ValueError("Acoustic file differs from source manifest")
    raw = loadmat(path, variable_names=["vel_beam"])["vel_beam"]
    assert raw.shape == (4135, 4, 20)
    bounds = [0, int(.4*len(raw)), int(.6*len(raw)), len(raw)]
    ix = ["train","pilot","test"].index(stage)
    start, stop = bounds[ix:ix+2]
    count = (stop-start)//32
    return raw[start:start+32*count].reshape(count,32,4,20), start+32*np.arange(count)


def windows(blocks, starts, cell):
    raw = blocks[:,:,:,cell-1].astype(float)
    valid = np.isfinite(raw[:,:8]).all(axis=(1,2)) & np.isfinite(raw[:,7+LEADS]).all(axis=(1,2))
    raw = raw[valid]
    if len(raw) == 0:
        return None
    prefix = raw[:,:8] @ W.T
    last = prefix[:,-1]
    x = np.column_stack(((prefix-last[:,None]).reshape(len(raw),-1),last))
    return x, last, raw[:,7+LEADS], starts[valid]


def fit():
    x,last,beams,starts = windows(*partition("train"),11)
    target = (beams@W.T-last[:,None]).reshape(len(x),-1)
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale<1e-12] = 1
    z = (x-mean)/scale
    intercept = target.mean(0)
    coef = np.linalg.solve(z.T@z + .001*len(x)*np.eye(z.shape[1]), z.T@(target-intercept))
    seal(OUT/"acoustic_fit.json", dict(mean=mean.tolist(), scale=scale.tolist(), intercept=intercept.tolist(),
         coefficient=coef.tolist(), source_sha256=json.loads(SOURCE.read_text())["sha256"], starts=starts.tolist()))


def forecast(batch, fit):
    x,last,raw,starts = batch
    d = (((x-fit["mean"])/fit["scale"])@fit["coefficient"]+fit["intercept"]).reshape(len(x),len(LEADS),3)
    anchor = (last[:,None]+.5*d)@Q.T
    return d,raw,raw-anchor,starts


def pilot():
    fit_path = OUT/"acoustic_fit.json"
    d,_,r,starts = forecast(windows(*partition("pilot"),11), json.loads(fit_path.read_text()))
    gap = (2/d[0].size)*np.einsum("ntj,ntj->n",r,d@W)
    second = np.einsum("ntj,nuj->jtu",r,r)/len(r)
    seal(OUT/"acoustic_pilot.json",dict(fit_sha256=digest(fit_path), second=second.tolist(),
         costly=float(np.quantile(abs(gap),.75)), starts=starts.tolist()))


def native_minimax(norms):
    energy = norms**2
    if energy.sum()==0:
        return np.full(len(norms),1/len(norms))
    p = energy/energy.sum()
    j = int(p.argmax())
    if p[j] <= .5 or p[j] == 1:
        return p
    other = energy.copy()
    other[j] = 0.
    pooled = np.sqrt(other.sum())
    p = other/other.sum() * (pooled/(norms[j]+pooled))
    p[j] = norms[j]/(norms[j]+pooled)
    return p


def normalized(value):
    return value/value.sum() if value.sum()>0 else np.full(len(value),1/len(value))


def all_outcomes(r,coef,p):
    by_lead = r*coef * (2/(len(r)*3))
    if p is None:
        per_time = by_lead.sum(axis=1)
        return np.full(16,1/16), np.array([4*(per_time[a]+per_time[b]) for a,b in product(range(4),range(4,8))])
    use = p>0.
    if np.any((~use) & np.any(abs(coef)>0,axis=0)):
        raise ValueError("Observed a nonzero forecast coefficient with zero sampling probability")
    return p[use], by_lead.sum(axis=0)[use]/p[use]


def test():
    fit_path = OUT/"acoustic_fit.json"
    design = json.loads((OUT/"acoustic_pilot.json").read_text())
    assert design["fit_sha256"] == digest(fit_path)
    fit = json.loads(fit_path.read_text())
    blocks, starts = partition("test")
    rows = []
    for cell in range(1,21):
        batch = windows(blocks,starts,cell)
        if batch is None:
            continue
        contrasts, beams, residuals, labels = forecast(batch,fit)
        for d,b,r,start in zip(contrasts,beams,residuals,labels):
            target = b@W.T
            midpoint = (b-r)@W.T
            gap = np.mean((target-midpoint+.5*d)**2-(target-midpoint-.5*d)**2)
            coef = d@W
            norms = np.linalg.norm(coef,axis=0)
            pilot_power = np.einsum("tj,jtu,uj->j",coef,design["second"],coef)
            rules = dict(native_minimax=native_minimax(norms), native_norm=normalized(norms),
                         pilot=normalized(np.sqrt(np.maximum(pilot_power,0.))),
                         uniform=np.full(4,.25), sparse_times=None)
            singular = np.linalg.svd(d,compute_uv=False)
            for name,p in rules.items():
                prob,values = all_outcomes(r,coef,p)
                _,ideal = all_outcomes((r@W.T)@Q.T,coef,p)
                np.testing.assert_allclose([prob@values,prob@ideal],gap,atol=2e-12)
                wrong = float(prob@((values>0)!=(gap>0)))
                costly = abs(gap)>design["costly"]
                rows.append(dict(cell=cell,start=int(start),design=name,gap=gap,
                      mse=prob@((values-gap)**2),bias=prob@values-gap,ideal_mse=prob@((ideal-gap)**2),
                      wrong=wrong,costly=int(costly),costly_wrong=wrong*costly,regret=wrong*abs(gap),
                      rank=int((singular>singular[0]*1.e-10).sum()),s1=singular[0],s2=singular[1],s3=singular[2],
                      certified=bool(singular[2]<=.5*singular[1])))
    pd.DataFrame(rows).to_csv(OUT/"acoustic_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})


def stats():
    frame = pd.read_csv(OUT/"acoustic_windows.csv.gz")
    results = []
    for cell,g in frame.groupby("cell"):
        wide = g.pivot(index="start",columns="design",values="mse")
        best = wide[["pilot","sparse_times","native_norm"]].mean().min()
        idx = np.random.default_rng(74060).integers(len(wide),size=(20000,(len(wide)+4)//5))
        idx = ((idx[:,:,None]+np.arange(5))%len(wide)).reshape(len(idx),-1)[:,:len(wide)]
        sampled = wide.to_numpy()[idx].mean(axis=1)
        col = list(wide.columns)
        denom = sampled[:,[col.index(k) for k in ("pilot","sparse_times","native_norm")]].min(axis=1)
        for name,d in g.groupby("design"):
            lo,hi = np.quantile(np.sqrt(sampled[:,col.index(name)]/denom),[.025,.975])
            results.append(dict(cell=cell,design=name,windows=len(d),rank3=int(d["rank"].eq(3).sum()),
                certified=int(d.certified.sum()),rmse=np.sqrt(d.mse.mean()),relative=np.sqrt(d.mse.mean()/best),
                lower=lo,upper=hi,mean_bias=d.bias.mean(),ideal_ratio=np.sqrt(d.ideal_mse.mean()/d.mse.mean()),
                wrong=d.wrong.mean(),costly_windows=int(d.costly.sum()),costly_wrong=d.costly_wrong.mean(),
                wrong_given_costly=d.costly_wrong.sum()/d.costly.sum() if d.costly.sum() else np.nan,regret=d.regret.mean()))
    output = pd.DataFrame(results)
    output.to_csv(OUT/"acoustic_summary.csv",index=False)
    print(output[output.cell==11].to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","pilot","test","stats"))
    stage = parser.parse_args().stage
    {"fit":fit,"pilot":pilot,"test":test,"stats":stats}[stage]()
