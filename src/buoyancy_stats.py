"""Paired performance conditional on four fixed Rayleigh numbers."""
import numpy as np
import pandas as pd
from wake_stats import OUT


def summarize():
    df=pd.read_csv(OUT/"buoyancy_trajectories.csv")
    keys=["log_ra","trajectory","model","policy"]
    assert len(df)==4*5*3*3 and not df.duplicated(keys).any()
    assert df.groupby(keys[:2]).energy.nunique().eq(1).all()
    assert df["count"].eq(4*512*128*15//16*2).all()
    ss=df.sse_u+df.sse_v
    df["relative_l2"]=np.sqrt(ss/df.energy)
    df["rmse"]=np.sqrt(ss/df["count"])
    rows=[]
    for metric in ("relative_l2","rmse"):
        wide=df.pivot(index=keys[:3],columns="policy",values=metric)
        np.testing.assert_array_equal(wide.blind,wide.self)
        wide["reading"]=wide.self-wide.observed
        assert np.all(wide.xs("persistence",level="model").reading==0)
        rows.append(wide.reset_index().assign(metric=metric))
    data=pd.concat(rows,ignore_index=True)
    by=data.groupby(["log_ra","model","metric"])[["blind","self","observed","reading"]].mean().reset_index()
    all_ra=by.groupby(["model","metric"])[["blind","self","observed","reading"]].mean().reset_index().assign(log_ra="all")
    pd.concat([by,all_ra],ignore_index=True).to_csv(OUT/"buoyancy_means.csv",index=False)
    ep=["blind","observed","reading"]
    values=data[data.metric=="relative_l2"].set_index(keys[:3])[ep]
    diff=values.xs("FNO",level="model")-values.xs("UNetClassic",level="model")
    rng=np.random.default_rng(20261130)
    draws=[]
    for ra,group in diff.groupby(level="log_ra"):
        x=group.sort_index().to_numpy()
        assert x.shape==(5,3)
        draws.append(x[rng.integers(5,size=(60000,5))].mean(1))
    lo,hi=np.quantile(np.mean(draws,axis=0),[.025/3,1-.025/3],axis=0)
    stats=pd.DataFrame(dict(contrast=ep,FNO_minus_UNet=diff.mean().values,lower=lo,upper=hi,
                            positive_trajectories=(diff>0).sum().values))
    stats.to_csv(OUT/"buoyancy_contrasts.csv",index=False)
    print(all_ra.to_string(index=False))
    print(stats.to_string(index=False))


if __name__=="__main__":
    summarize()
