"""Estimate the value of matching released actions to their current flow."""
import numpy as np
import pandas as pd
from wake_stats import OUT


def summarize():
    data=pd.read_csv(OUT/"hydro_actions.csv.gz")
    assert len(data)==1836 and not data.duplicated(["actor","start","arm","step"]).any()
    np.testing.assert_allclose(data.cost,5*data.dissipation+2*data.penalty,atol=5e-7,rtol=1e-6)
    canonical=data[data.start==-1].groupby("actor")[["cost","dissipation","penalty"]].mean()
    canonical.to_csv(OUT/"hydro_reset.csv")
    trial=data[data.start>=0].copy()
    idx=["actor","start","step"]
    aa=["a0","a1","a2","a3","penalty"]
    observed=trial[trial.arm=="observed"].set_index(idx)[aa].sort_index()
    donor=trial[trial.arm=="donor"].copy()
    donor["start"]=donor.start.astype(int)^1
    np.testing.assert_array_equal(observed.values,donor.set_index(idx)[aa].sort_index().values)
    means=trial.groupby(["actor","start","pair","arm"])[["cost","dissipation","penalty"]].mean()
    means.to_csv(OUT/"hydro_starts.csv")
    w=means.cost.unstack("arm")
    w["benefit"]=w.donor-w.observed
    a,b=[w.xs(m,level="actor").groupby(level="pair").mean() for m in ("ppo","gppo")]
    x=pd.DataFrame(dict(ppo_benefit=a.benefit,gppo_benefit=b.benefit,
                        benefit_difference=b.benefit-a.benefit,observed_difference=b.observed-a.observed))
    assert x.shape==(16,4)
    rng=np.random.default_rng(20261130)
    draw=x.to_numpy()[rng.integers(16,size=(60000,16))].mean(1)
    lo,hi=np.quantile(draw,[.025/4,1-.025/4],axis=0)
    stats=pd.DataFrame(dict(contrast=x.columns,estimate=x.mean().values,lower=lo,upper=hi,positive_pairs=(x>0).sum().values))
    stats.to_csv(OUT/"hydro_contrasts.csv",index=False)
    print(canonical)
    print(w.groupby(level="actor").mean())
    print(stats.to_string(index=False))


if __name__=="__main__":
    summarize()
