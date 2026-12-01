"""Design the velocity channel from the issued correction; integrate finite audit designs exactly."""
import argparse
import numpy as np
import pandas as pd

from packet_data import MODELS
from packet_stats import resample
from wake_stats import OUT


def unit_directions(d):
    norm=np.linalg.norm(d,axis=-1)
    q=np.divide(d,norm[...,None],out=np.zeros_like(d),where=norm[...,None]>0)
    q[...,0]+=(norm==0)
    return q,norm


def read_scalar(velocity,direction):
    """The emulated instrument releases one signed scalar per site and lead."""
    return np.einsum("tni,tni->tn",velocity,direction)


def aligned_contribution(readings,prior_readings,magnitude):
    if readings.ndim!=2 or prior_readings.shape!=readings.shape or magnitude.shape!=readings.shape:
        raise ValueError("Expected time by site arrays of scalar readings")
    return float(np.mean((readings-prior_readings)*magnitude))


def lottery(r,d,basis,uniform=False):
    # Columns of each site's basis are the two legally selectable fixed axes.
    rx=np.einsum("tni,nij->tnj",r,basis)
    dx=np.einsum("tni,nij->tnj",d,basis)
    weights=np.linalg.norm(dx,axis=0)
    total=weights.sum(axis=1,keepdims=True)
    prob=np.divide(weights,total,out=np.full_like(weights,.5),where=total>0)
    if uniform: prob=np.full_like(weights,.5)
    terms=np.mean(rx*dx,axis=0)
    # On a rank-one site only its nonzero component is ever drawn.
    estimate=np.divide(terms,prob,out=np.zeros_like(terms),where=prob>0)
    centered=estimate-terms.sum(1,keepdims=True)
    variance=np.sum(prob*centered**2)/r.shape[1]**2
    noise=np.divide(weights**2,prob,out=np.zeros_like(weights),where=prob>0).sum()/(r.shape[0]*r.shape[1])**2
    return variance,noise


def phase_scores(y,anchor,d):
    n,h,w,_=d.shape
    r=y-anchor
    d=d.reshape(n,h*w,2); r=r.reshape(n,h*w,2)
    terms=np.sum(r*d,axis=-1)
    target=terms.mean()
    direction,norm=unit_directions(d)
    ys=read_scalar(y.reshape(n,-1,2),direction)
    zs=read_scalar(np.broadcast_to(anchor,y.shape).reshape(n,-1,2),direction)
    scalar=aligned_contribution(ys,zs,norm)
    np.testing.assert_allclose(scalar,target,rtol=2e-10,atol=1e-14)
    noise=np.square(d).sum()/(n*h*w)**2
    pairs_space=terms.mean(axis=0).reshape(h,w//2,2)
    vs=np.square(np.diff(pairs_space,axis=-1)).sum()/(h*w)**2
    vt=np.square(terms[::2]-terms[1::2]).sum()/(n*h*w)**2
    gram=np.einsum("tni,tnj->nij",d,d)
    _,spectral=np.linalg.eigh(gram)
    xy=np.broadcast_to(np.eye(2),gram.shape)
    return target,dict(aligned=(0.,noise),full=(0.,noise),half_sites=(vs,2*noise),
                       half_times=(vt,2*noise),site_fixed=lottery(r,d,spectral),
                       xy_weighted=lottery(r,d,xy),xy_uniform=lottery(r,d,xy,True))


def score_window(y,z,paid,free,refresh,sigma):
    y=y.astype(float);z=z.astype(float)[None]
    d=paid-free
    exact=np.mean((y[:,~refresh]-free[:,~refresh])**2-(y[:,~refresh]-paid[:,~refresh])**2)
    anchor=np.mean((z[:,~refresh]-free[:,~refresh])**2-(z[:,~refresh]-paid[:,~refresh])**2)
    times,_,_,_=d.shape
    rows=[]
    for a in range(16):
        i,j=divmod(a,4)
        sl=(slice(None),slice(i,None,4),slice(j,None,4))
        if refresh[i,j]: continue
        v,design=phase_scores(y[sl],z[sl],d[sl])
        for rule,(variance,noise) in design.items():
            rows.append(dict(phase=a,design=rule,truth=exact,estimate=anchor+v,lattice_error=(anchor+v-exact)**2,
                             within_variance=variance,noise_variance=sigma**2*noise))
    assert len(rows)==105
    np.testing.assert_allclose(np.mean([a["estimate"] for a in rows]),exact,rtol=2e-10,atol=1e-14)
    return rows


def stats():
    effects=[]; tables=[]
    rng=np.random.default_rng(74056)
    for scene,models in MODELS.items():
        df=pd.read_csv(OUT/f"packet_{scene}_directions.csv")
        for model in models:
            frame=df[df.model==model].copy()
            for noisy in (False,True):
                frame["design_mse"]=frame.lattice_error+frame.within_variance+(frame.noise_variance if noisy else 0)
                g=frame.groupby(["group","sim","design"]).design_mse.mean().unstack("design")
                m=g.groupby("group").mean().mean()
                draws=resample(g,scene,rng)
                names=list(g.columns)
                denom=np.minimum(draws[:,names.index("half_sites")],draws[:,names.index("half_times")])
                for design in names:
                    ratio=np.sqrt(draws[:,names.index(design)]/denom)
                    alpha=.025/3 if model==models[0] and not noisy and design=="site_fixed" else .025
                    lo,hi=np.quantile(ratio,[alpha,1-alpha])
                    tables.append(dict(scene=scene,model=model,noisy=noisy,design=design,rmse=np.sqrt(m[design]),
                        ratio=np.sqrt(m[design]/min(m.half_sites,m.half_times)),lower=lo,upper=hi))
                effects.extend(g.reset_index().assign(scene=scene,model=model,noisy=noisy).to_dict("records"))
    pd.DataFrame(tables).to_csv(OUT/"directional_summary.csv",index=False)
    pd.DataFrame(effects).to_csv(OUT/"directional_by_record.csv",index=False)
    print(pd.DataFrame(tables).query("not noisy and design=='site_fixed'").to_string(index=False))


def check():
    # Enumerate all 2^4 possible observations for four two-component probe sites.
    from itertools import product
    rng=np.random.default_rng(18192)
    r=rng.normal(size=(4,4,2));d=rng.normal(size=r.shape)
    directions=np.linalg.eigh(np.einsum("tni,tnj->nij",d,d))[1]
    v,noise=lottery(r,d,directions)
    rx=np.einsum("tni,nij->tnj",r,directions);dx=np.einsum("tni,nij->tnj",d,directions)
    s=np.linalg.norm(dx,axis=0);p=s/s.sum(1,keepdims=True)
    means=[];weights=[];sd=[]
    for choice in product(range(2),repeat=4):
        ix=np.arange(4);c=list(choice)
        w=p[ix,c]
        means.append(np.mean(rx[:,ix,c]*dx[:,ix,c]/w))
        weights.append(np.prod(w))
        sd.append(np.sum((dx[:,ix,c]/w)**2)/16**2)
    expected=np.mean((r*d).sum(-1))
    np.testing.assert_allclose(np.dot(weights,means),expected,rtol=1e-14)
    np.testing.assert_allclose(np.dot(weights,(np.array(means)-expected)**2),v)
    np.testing.assert_allclose(np.dot(weights,sd),noise)
    for d0 in (np.zeros_like(d),d*np.array([1,0])):
        eye=np.broadcast_to(np.eye(2),(4,2,2))
        np.testing.assert_allclose(lottery(r,d0,eye)[0],0,atol=1e-24)
    q,n=unit_directions(d)
    np.testing.assert_allclose(aligned_contribution(read_scalar(r,q),np.zeros(r.shape[:2]),n),expected)
    # Sharpness of the fixed-site worst-case variance, tested on the attaining residual.
    D=d[:,0]@directions[0]
    norms=np.linalg.norm(D,axis=0);p=norms/norms.sum()
    witness=np.stack((np.sqrt(p[1]/p[0])*D[:,0],-np.sqrt(p[0]/p[1])*D[:,1]),axis=1)
    residual=witness/np.linalg.norm(witness)
    worst=lottery(residual[:,None],D[:,None],np.eye(2)[None])[0]*len(D)**2
    np.testing.assert_allclose(worst,2*norms.prod())
    print("All finite-design, scalar-channel, rank-degeneracy and sharpness checks passed.")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=("stats","check"));a=parser.parse_args()
    if a.mode=="stats": stats()
    else: check()
