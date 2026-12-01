"""An unbiased fixed-beam measurement attaining the minimax variance for a planar contrast."""
import argparse
import json
import hashlib

import numpy as np
import pandas as pd

from directional_audit import lottery,phase_scores
from packet_data import MODELS
from packet_stats import resample
from wake_stats import OUT


def beams(d):
    """Return physical beam axes, temporal decoding weights and their probabilities.
    d has shape (number of leads, number of sites, 2). No velocity labels enter.
    """
    t,n,_=d.shape
    u,s,vh=np.linalg.svd(d.transpose(1,0,2),full_matrices=False)
    large,small=s.T
    total=large+small
    divisor=large+2*small
    p=np.divide(large,divisor,out=np.ones(n),where=divisor>0)
    # For exactly rank-one matrices only the first beam has nonzero probability.
    c=np.sqrt(np.divide(large,2*total,out=np.ones(n),where=total>0))
    b=np.sqrt(np.maximum(0,1-c*c))
    principal=np.stack((np.ones(n),np.zeros(n)),axis=1)
    coords=np.stack((principal,np.stack((c,b),axis=1),np.stack((c,-b),axis=1)),axis=1)
    axes=coords@vh
    weights=(u@coords.transpose(0,2,1))*total[:,None,None]/t
    probs=np.stack((p,small/np.where(divisor>0,divisor,1),small/np.where(divisor>0,divisor,1)),axis=1)
    return axes,weights,probs


def receive(readings,weights):
    """Decode one scalar per lead. Each site uses its selected temporal weights."""
    if readings.ndim!=2 or weights.shape!=readings.shape:
        raise ValueError("Expected scalar time series with matching decoder weights")
    return np.sum(readings*weights,axis=1)


def beam_variance(residual,d):
    axes,weights,prob=beams(d)
    estimates=[]
    for j in range(3):
        scalars=np.einsum("tni,ni->nt",residual,axes[:,j])
        estimates.append(receive(scalars,weights[:,:,j]))
    estimates=np.stack(estimates,axis=1)
    truth=np.sum(residual*d,axis=-1).mean(axis=0)
    np.testing.assert_allclose(np.sum(prob*estimates,axis=1),truth,rtol=2e-9,atol=2e-14)
    n=len(truth)
    variance=np.sum(prob*(estimates-truth[:,None])**2)/n**2
    noise_factor=np.sum(prob*np.sum(weights**2,axis=1))/n**2
    return variance,noise_factor


def pilot_axis(y,z,paid,free,mask):
    residual=y[:,mask].astype(float)-z[None,mask]
    delta=(paid-free)[:,mask]
    by_component=np.mean(residual*delta,axis=(0,1))
    return dict(x_error=by_component[1]**2,y_error=by_component[0]**2)


def axis_lock(scene):
    from packet_stats import verify_lock
    verify_lock(scene)
    p=OUT/f"packet_{scene}_axis_pilot.csv"
    d=pd.read_csv(p)
    risk=d.groupby(["model","group","sim"])[["x_error","y_error"]].mean().groupby(["model","group"]).mean().groupby("model").mean()
    axes={m:int(row.y_error<row.x_error) for m,row in risk.iterrows()}
    text=json.dumps(dict(pilot_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),axis=axes),indent=2,sort_keys=True)+"\n"
    dest=OUT/f"packet_{scene}_axis_lock.json"
    if dest.exists() and dest.read_text()!=text: raise ValueError("Fixed axis pilot changed")
    dest.write_text(text)


def verify_axis(scene):
    from packet_stats import verify_lock
    verify_lock(scene)
    lock=json.loads((OUT/f"packet_{scene}_axis_lock.json").read_text())
    assert lock["pilot_sha256"]==hashlib.sha256((OUT/f"packet_{scene}_axis_pilot.csv").read_bytes()).hexdigest()
    return lock["axis"]


def assess(y,z,paid,free,refresh,sigma,fixed):
    y=y.astype(float);z=z.astype(float)[None]
    delta=paid-free
    truth=np.mean((y[:,~refresh]-free[:,~refresh])**2-(y[:,~refresh]-paid[:,~refresh])**2)
    anchor=np.mean((z[:,~refresh]-free[:,~refresh])**2-(z[:,~refresh]-paid[:,~refresh])**2)
    rows=[]
    for phase in range(16):
        i,j=divmod(phase,4)
        if refresh[i,j]: continue
        sl=(slice(None),slice(i,None,4),slice(j,None,4))
        target,variants=phase_scores(y[sl],z[sl],delta[sl])
        t=y.shape[0]
        d=delta[sl].reshape(t,-1,2)
        r=(y[sl]-z[sl]).reshape(t,-1,2)
        variants["three"]=beam_variance(r,d)
        variants["one_shared"]=beam_variance(r.reshape(-1,1,2),d.reshape(-1,1,2))
        n=d.shape[1]
        variants["pilot_fixed"]=(0.,np.sum(d[...,fixed]**2)/(t*n)**2)
        fixed_value=np.mean(r[...,fixed]*d[...,fixed])
        for name,(variance,noise) in variants.items():
            value=anchor+(fixed_value if name=="pilot_fixed" else target)
            rows.append(dict(phase=phase,design=name,truth=truth,expected=value,
                             squared_error=(value-truth)**2,within_variance=variance,noise_variance=sigma**2*noise))
    return rows


def stats():
    rng=np.random.default_rng(74057)
    rows=[]
    for scene,models in MODELS.items():
        d=pd.read_csv(OUT/f"packet_{scene}_confirm_directions.csv")
        for model in models:
            part=d[d.model==model].copy()
            for noisy in (False,True):
                part["risk"]=part.squared_error+part.within_variance+(part.noise_variance if noisy else 0)
                risk=part.groupby(["group","sim","design"]).risk.mean().unstack("design")
                means=risk.groupby("group").mean().mean()
                draws=resample(risk,scene,rng)
                names=list(risk.columns)
                ref=np.minimum(draws[:,names.index("half_sites")],draws[:,names.index("half_times")])
                for name in names:
                    ratio=np.sqrt(draws[:,names.index(name)]/ref)
                    tail=.025/3 if name=="three" and model==models[0] and not noisy else .025
                    lo,hi=np.quantile(ratio,[tail,1-tail])
                    rows.append(dict(scene=scene,model=model,noise=noisy,design=name,rmse=np.sqrt(means[name]),
                        relative=np.sqrt(means[name]/min(means.half_times,means.half_sites)),lower=lo,upper=hi,
                        rmse_vs_full=np.sqrt(means[name]/means.full)))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"three_direction_summary.csv",index=False)
    print(d[(d.design=="three")&(~d.noise)].to_string(index=False))


def check():
    rng=np.random.default_rng(673)
    for s1,s2 in [(1.,1.),(3.,.4),(8.,1e-8),(.6,0.),(0.,0.)]:
        D=np.diag([s1,s2])
        Q,A,P=beams(D[:,None,:]);Q,A,P=Q[0],A[0]*2,P[0]
        atoms=np.stack([np.outer(A[:,j],Q[j]) for j in range(3)])
        np.testing.assert_allclose(P@atoms.reshape(3,4),D.ravel(),atol=1e-14)
        E=(atoms-D).reshape(3,4)
        cov=E.T@(P[:,None]*E)
        np.testing.assert_allclose(np.linalg.eigvalsh(cov),[0,0,s1*s2,s1*s2],atol=1e-13)
    r=rng.normal(size=(8,5,2));d=rng.normal(size=r.shape)
    var,noise=beam_variance(r,d)
    axes,wt,pr=beams(d)
    simulated=[]
    for _ in range(20000):
        which=(rng.random((5,1))>np.cumsum(pr,axis=1)).sum(1).clip(max=2)
        q=axes[np.arange(5),which]
        scalar=np.einsum("tni,ni->nt",r,q)
        simulated.append(receive(scalar,wt[np.arange(5),:,which]).mean())
    assert abs(np.var(simulated)-var)<.04*var and noise>0
    print("Three-beam unbiasedness, full covariance spectrum, scalar decoding and sampled variance verified.")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("lock","stats","check"));p.add_argument("scene",choices=MODELS,nargs="?")
    a=p.parse_args()
    if a.stage=="stats": stats()
    elif a.stage=="check": check()
    else: axis_lock(a.scene)
