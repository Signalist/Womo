"""Simultaneous full-horizon comparisons and equivalence against fixed decision tolerances."""
import numpy as np
import pandas as pd
from wake_stats import OUT


def statistics():
    data=pd.read_csv(OUT/"long_flow_actions.csv.gz")
    keys=["re","actor","arm","start","step"]
    assert len(data)==3*2*3*12*96 and not data.duplicated(keys).any()
    assert set(data.re)=={32,40,48} and set(data.arm)=={"observed","donor","constant"}
    assert set(data.start)==set(range(12)) and set(data.step)==set(range(96)) and set(data.actor)=={"ppo","gppo"}
    assert np.isfinite(data.select_dtypes("number")).all().all()
    from long_flow import controls
    action_cols=["a0","a1","a2","a3"]
    for actor,fixed in controls().items():
        actual=data.loc[(data.actor==actor)&(data.arm=="constant"),action_cols].to_numpy()
        np.testing.assert_allclose(actual-np.asarray(fixed)[None,:],0.,atol=5e-8,rtol=0)
    native=np.square(data[action_cols]).sum(axis=1)
    np.testing.assert_allclose(data.penalty,native,atol=1e-7)
    np.testing.assert_allclose(data.cost,5*data.dissipation+2*data.penalty,rtol=1e-6,atol=1e-6)
    a=data[data.arm=="observed"].set_index(["re","actor","start","step"]).sort_index()
    donor=data[data.arm=="donor"].copy()
    donor.start=donor.start.astype(int)^1
    b=donor.set_index(["re","actor","start","step"]).sort_index()
    np.testing.assert_array_equal(a[["a0","a1","a2","a3","penalty"]],b[["a0","a1","a2","a3","penalty"]])
    cols=["cost","penalty","dissipation"]
    sub=data.assign(period=pd.cut(data.step,[-1,11,47,95],labels=["1-12","13-48","49-96"]))
    pieces=sub.groupby(["re","start","actor","arm","period"],observed=True)[cols].mean().reset_index()
    total=sub.groupby(["re","start","actor","arm"])[cols].mean().reset_index().assign(period="1-96")
    full=pd.concat([pieces,total],ignore_index=True)
    full.to_csv(OUT/"long_flow_starts.csv",index=False)
    means=full.groupby(["re","actor","arm","period"])[cols].mean()
    means["dissipation_cost"]=5*means.dissipation
    means["action_cost"]=2*means.penalty
    np.testing.assert_allclose(means.cost,means.dissipation_cost+means.action_cost,rtol=1e-6)
    means.to_csv(OUT/"long_flow_component_means.csv")
    c=total.assign(pair=total.start//2).groupby(["pair","re","actor","arm"]).cost.mean().unstack(["actor","arm"])
    c.mean(axis=0).to_csv(OUT/"long_flow_means.csv")
    def endpoints(z):
        p, g=z[...,0],z[...,1]
        op,dp,cp=p[...,0],p[...,1],p[...,2]
        og,dg,cg=g[...,0],g[...,1],g[...,2]
        return np.stack([og-op,(cp-op)/op,(cg-og)/og,(dp-op)/op,(dg-og)/og,(dg-og)/og-(dp-op)/op],axis=-1)
    # Last dimensions are [observed, donor, constant] and [PPO, GPPO].
    # Swap the indices above into an array with arms then actors.
    def matrix(table):
        return np.stack([table.loc[:,[(a,t) for t in ("observed","donor","constant")]].values for a in ("ppo","gppo")],axis=-1)
    pairs=c.groupby(level="pair").mean()
    m=matrix(pairs)
    rng=np.random.default_rng(99383)
    ids=rng.integers(6,size=(60000,6))
    samples=endpoints(m[ids].mean(1))
    lo,hi=np.quantile(samples,[.025/6,1-.025/6],axis=0)
    labels=["gppo_minus_ppo_observed","constant_excess_ppo","constant_excess_gppo","donor_excess_ppo","donor_excess_gppo","donor_excess_difference"]
    est=endpoints(m.mean(0))
    tab=pd.DataFrame(dict(contrast=labels,estimate=est,lower=lo,upper=hi))
    tab["relative_equivalence_2pct"]=["n/a" if i in (0,5) else str(bool(l>-.02 and u<.02)).lower() for i,(l,u) in enumerate(zip(lo,hi))]
    tab.to_csv(OUT/"long_flow_contrasts.csv",index=False)
    rows=[]
    for re,block in c.groupby(level="re"):
        for label,value in zip(labels,endpoints(matrix(block).mean(0))):rows.append(dict(re=re,contrast=label,estimate=value))
    pd.DataFrame(rows).to_csv(OUT/"long_flow_by_re.csv",index=False)
    print(tab.to_string(index=False))


if __name__=="__main__":statistics()
