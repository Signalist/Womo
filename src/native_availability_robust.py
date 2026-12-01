"""Check one status-independent safeguard on natural missingness cases."""

import json

import numpy as np
import pandas as pd

from native_air import FIT as FORECAST, TEST, get_archive, limited, sha, station_bytes
from native_availability import OUT, TABLE, groups, prefix_windows
from native_exchange import optimize
from native_exchange_weather import model_pair
from native_menu import error_matrix, probabilities
from native_menu_weather import BASIS, MASKS
from native_slack import geometry


def whiten(H):
    values, basis=np.linalg.eigh(H)
    root=np.zeros_like(values)
    supported=values>1e-12*values[-1]
    root[supported]=1/np.sqrt(values[supported])
    return (basis*root)@basis.T


def screen(p, q, H0, Hq):
    cross=Hq[:9,9:]
    strength=np.linalg.norm(whiten(H0[:9,:9])@cross@whiten(H0[9:,9:]),ord=2)
    step=min(1.,.01/strength) if strength else 1.
    return p+step*(q-p), step


def controls():
    diag=np.array([1.,.25,1.,.25])
    H0=np.diag(diag)
    H=H0.copy()
    H[1,3]=H[3,1]=.125
    clipped=H0+.02*(H-H0)
    np.testing.assert_allclose(np.linalg.eigvalsh(H)[-1],1.)
    def max_ratio(cov):
        best=0.
        for binary in range(1,16):
            use=[j for j in range(4) if binary&(1<<j)]
            idx=np.ix_(use,use)
            best=max(best,np.linalg.eigvalsh(cov[idx])[-1]/np.linalg.eigvalsh(H0[idx])[-1])
        return best
    free,protected=max_ratio(H),max_ratio(clipped)
    np.testing.assert_allclose([free,protected],[1.5,1.01],atol=1e-12)
    return {"grid_count":15,"original_cap_ratio":free,"attenuated_max_ratio":protected}


def run():
    lock=json.loads(FORECAST.read_text())
    raw=get_archive()
    assert sha(raw)==lock["archive_sha256"]
    datasets=station_bytes(raw)
    moment=np.array(lock["full"]["moments"]["covariance"])[:18,:18]
    rows=[]
    for site in TEST:
        rec,t,status,_,_=prefix_windows(datasets[site],2,lock)
        count=status.sum(axis=1)
        use=(count>0)&(count<18)
        a=status[use]
        f=model_pair(rec,lock["reduced"],lock["full"],limited)[use,:18]
        d=-f @ BASIS/9
        dates=(t[use].normalize()-pd.Timestamp("2016-03-01")).days//28
        r=np.where(a,rec.future[use,:18]-f[:,:,2]-lock["full"]["moments"]["center"][:18],0.)
        p=probabilities(d,moment)
        weights,H,cross=geometry(d,p)
        for j,(draw,H0,C) in enumerate(zip(p,H,cross)):
            q,*_=optimize(draw,H0,C,moment,.01)
            known=error_matrix(weights[j:j+1],d[j:j+1],q[None])[0]
            chosen,step=screen(draw,q,H0,known@known.T)
            revised=error_matrix(weights[j:j+1],d[j:j+1],chosen[None])[0]
            Hnew=revised@revised.T
            base=np.linalg.eigvalsh(H0)[-1]
            assert np.linalg.eigvalsh(1.01*H0-Hnew)[0]>=-5e-10*base
            idx=np.flatnonzero(a[j])
            worst_new=np.linalg.eigvalsh(Hnew[np.ix_(idx,idx)])[-1]
            worst_old=np.linalg.eigvalsh(H0[np.ix_(idx,idx)])[-1]
            ratio=worst_new/worst_old if worst_old>0 else 1.
            assert ratio<=1.01+5e-10
            err=np.einsum("mio,mi->mo",weights[j],r[j,MASKS]) - d[j].T @ r[j]
            err=err*18/count[use][j]
            mse=np.einsum("mi,mi->m",err,err)
            rows.append({"site":site,"cluster":int(dates[j]),"step":step,"restricted_cap":ratio,
                         "mse":float(chosen@mse),"baseline_mse":float(draw@mse)})
    values=pd.DataFrame(rows)
    grouped=values.groupby(["cluster","site"]).mean().groupby("cluster").mean()
    summaries=grouped.mean()
    frame=pd.read_csv(TABLE,float_precision="round_trip")
    count=frame.query("incomplete").windows.sum()
    assert len(values)==count
    partial=groups(frame,True)
    rng=np.random.default_rng(70213)
    draws=rng.integers(len(partial),size=(50_000,len(partial)))
    metadata_comparisons={}
    for a,b in (("count","plugin"),("certified_bitmap","plugin"),("count","certified_bitmap")):
        mse=partial[[f"mse_{a}",f"mse_{b}"]].to_numpy()
        actual=mse.mean(axis=0)
        sampled=mse[draws].mean(axis=1)
        metadata_comparisons[f"{a}_over_{b}"]={
            "ratio":float(np.sqrt(actual[0]/actual[1])),
            "descriptive_interval":np.quantile(np.sqrt(sampled[:,0]/sampled[:,1]),[.025,.975]).tolist()}
    out={"posthoc_partial_windows":len(values),"relative_cap":float(values.restricted_cap.max()),
         "mean_attenuation_factor":float(summaries.step),
         "rmse_ratio_to_independence":float(np.sqrt(summaries.mse/summaries.baseline_mse)),
         "operator_control":controls(),"metadata_comparisons":metadata_comparisons}
    payload=json.dumps(out,indent=2,allow_nan=False)+"\n"
    (OUT/"native_availability_robust.json").write_text(payload)
    print(payload,end="")


if __name__=="__main__":
    run()
