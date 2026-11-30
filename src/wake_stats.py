"""Condition-paired statistics for the frozen measured cylinder forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("results/icml")


def summarize():
    df = pd.read_csv(OUT / "wake_windows.csv.gz")
    assert len(df) == 20*3*4*3 and not df.duplicated(["re","start","model","policy"]).any()
    assert df["count"].eq(10*7680*2).all() and np.isfinite(df[["sse_u","sse_v","energy_u","energy_v"]]).all().all()
    assert df.groupby(["re","start"])[["energy_u","energy_v"]].nunique().eq(1).all().all()
    assert df.groupby("re").start.nunique().eq(3).all()
    totals = df.groupby(["stratum","re","model","policy"])[["sse_u","sse_v","energy_u","energy_v","count"]].sum()
    ss = totals.sse_u + totals.sse_v
    totals["rmse"] = np.sqrt(ss / totals["count"])
    totals["relative_l2"] = np.sqrt(ss / (totals.energy_u + totals.energy_v))
    rows=[]
    for metric in ("rmse","relative_l2"):
        wide=totals[metric].unstack("policy")
        wide["restart"] = wide.blind - wide.self
        wide["reading"] = wide.self - wide.observed
        wide["total"] = wide.blind - wide.observed
        np.testing.assert_allclose(wide.restart+wide.reading,wide.total)
        assert (wide.xs("persistence",level="model")[["restart","reading"]]==0).all().all()
        rows.append(wide.assign(metric=metric).reset_index())
    conditions=pd.concat(rows,ignore_index=True)
    conditions.to_csv(OUT/"wake_conditions.csv",index=False)
    avg=conditions.drop(columns="re").groupby(["stratum","model","metric"]).mean()
    group=conditions.drop(columns=["re","stratum"]).groupby(["model","metric"]).mean()
    pd.concat([avg.reset_index(),group.reset_index().assign(stratum="all")],ignore_index=True).to_csv(OUT/"wake_means.csv",index=False)
    native=conditions[conditions.metric=="rmse"].set_index(["stratum","re","model"])
    endpoints=["blind","observed","reading"]
    diff=native.xs("finetune",level="model")[endpoints]-native.xs("numerical",level="model")[endpoints]
    rng=np.random.default_rng(20261130)
    samples=[]
    for name in ("in_dist","out_dist"):
        x=diff.xs(name,level="stratum").sort_index().to_numpy()
        assert x.shape==(10,3)
        samples.append(x[rng.integers(10,size=(60000,10))].mean(1))
    draws=(samples[0]+samples[1])/2
    lower,upper=np.quantile(draws,[.025/3,1-.025/3],axis=0)
    stats=pd.DataFrame(dict(contrast=endpoints,finetuned_minus_numerical=diff.mean().to_numpy(),
                            lower=lower,upper=upper,positive_conditions=(diff>0).sum().to_numpy()))
    stats.to_csv(OUT/"wake_contrasts.csv",index=False)
    # A scale sensitivity examined after the primary analysis. Average per-condition
    # fractional gains, preserving the same stratum pairing as the primary family.
    saved=100*native.reading/native.self
    relative=saved.unstack("model")
    difference=relative.finetune-relative.numerical
    rng=np.random.default_rng(4116)
    batches=[a.values[rng.integers(10,size=(60000,10))].mean(1) for _,a in difference.groupby(level=0)]
    lo,hi=np.quantile(np.mean(batches,axis=0),[.025,.975])
    pd.DataFrame([dict(finetuned_pct=relative.finetune.mean(),numerical_pct=relative.numerical.mean(),
                       difference_pp=difference.mean(),pointwise_lower=lo,pointwise_upper=hi,
                       positive_conditions=(difference>0).sum())]).to_csv(OUT/"wake_relative_sensitivity.csv",index=False)
    print(stats.to_string(index=False))


if __name__=="__main__":
    summarize()
