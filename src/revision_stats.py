"""Paired component, hidden-response, calibration and episode-distribution summaries."""
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from innovation_control import COUNT, FRESH
from matched_control import OUT
from matched_stats import DRAWS


def crossed_bootstrap(table,keys,rng,reduce):
    seeds=sorted(table.index.get_level_values("seed").unique())
    ids=sorted(table.index.get_level_values("id").unique())
    matrix=table.loc[pd.MultiIndex.from_product([seeds,ids]),keys].to_numpy().reshape(len(seeds),len(ids),len(keys))
    assert np.isfinite(matrix).all()
    values=reduce(matrix.mean(axis=(0,1)))
    samples=[]
    for start in range(0,DRAWS,250):
        n=min(250,DRAWS-start)
        s=rng.integers(len(seeds),size=(n,len(seeds),1))
        e=rng.integers(len(ids),size=(n,1,len(ids)))
        samples.append(reduce(matrix[s,e].mean(axis=(1,2))))
    return values,np.concatenate(samples)


def components(means):
    b,s,o=np.moveaxis(means,-1,0)
    return np.stack((100*(b-s)/b,100*(s-o)/b,100*(b-o)/b),axis=-1)


def innovation():
    rows=[]
    rng=np.random.default_rng(117421)
    for cohort in ("original","fresh"):
        data=pd.read_csv(OUT/f"innovation_{cohort}.csv.gz")
        if cohort=="original":
            archived=pd.concat([pd.read_csv(OUT/f"neural_{split}.csv.gz") for split in FRESH])
            data=pd.concat([data,archived[archived.policy.isin(["observed","blind"])]])
        for (split,system,layout),d in data.groupby(["split","system","layout"]):
            wide=d.pivot(index=["seed","id"],columns="policy",values="J")
            keys=["blind","self","observed"]
            assert wide.shape==(5*COUNT,3) and set(wide)==set(keys)
            original=d.assign(origin=d.proposed.map(lambda v:tuple(json.loads(v)[0])))
            assert original.groupby(["seed","id"]).origin.nunique().eq(1).all()
            words=d.pivot(index=["seed","id"],columns="policy",values="actions")
            point,draw=crossed_bootstrap(wide,keys,rng,components)
            np.testing.assert_allclose(point[0]+point[1],point[2],atol=1e-12)
            for k,name in enumerate(("correction","reading","combined")):
                family=8 if k==1 and layout!="random" and cohort=="fresh" else 1
                tail=.025/family
                lo,hi=np.quantile(draw[:,k],[tail,1-tail])
                rows.append(dict(cohort=cohort,split=split,system=system,layout=layout,contrast=name,
                    estimate=point[k],lo=lo,hi=hi,family=family,episodes=COUNT,seeds=5,
                    changed_self_blind=(words.self!=words.blind).mean(),changed_real_self=(words.observed!=words.self).mean(),
                    blind=wide.blind.mean(),self_read=wide.self.mean(),measured=wide.observed.mean(),timeouts=int(d.timeouts.sum())))
    pd.DataFrame(rows).to_csv(OUT/"innovation_effects.csv",index=False)


def signed_response():
    raw=pd.read_csv(OUT/"innovation_response.csv.gz")
    rows=[]
    rng=np.random.default_rng(117422)
    for (model,split,system),d in raw.groupby(["model","split","system"]):
        table=d.pivot(index=["seed","id"],columns="layout",values="response_mse")
        assert table.shape==((5 if model=="neural" else 1)*COUNT,2)
        point,draw=crossed_bootstrap(table,["locked","crossed"],rng,lambda m:m[...,1]-m[...,0])
        lo,hi=np.quantile(draw,[.025/8,1-.025/8])
        rows.append(dict(model=model,split=split,system=system,locked=table.locked.mean(),
                         crossed=table.crossed.mean(),difference=point,lo=lo,hi=hi,episodes=COUNT))
    pd.DataFrame(rows).to_csv(OUT/"innovation_response_effects.csv",index=False)


def cost_distributions():
    interactions=[];matched=[]
    for split in FRESH:
        phys=pd.read_csv(OUT/f"matched_{split}.csv.gz")
        neural=pd.read_csv(OUT/f"neural_{split}.csv.gz")
        ids=set(neural.id)
        for (system,layout,policy),group in neural.groupby(["system","layout","policy"]):
            pm=phys[(phys.system==system)&(phys.layout==layout)&(phys.policy==policy)&phys.id.isin(ids)]
            assert pm.id.nunique()==COUNT
            matched.append(dict(split=split,system=system,layout=layout,policy=policy,episodes=COUNT,
                                physics=pm.J.mean(),neural=group.J.mean()))
        for system,group in phys.groupby("system"):
            p=group.pivot(index="id",columns=["layout","policy"],values="J")
            d=p["locked","blind"]-p["locked","observed"]-p["crossed","blind"]+p["crossed","observed"]
            top=math.ceil(.05*len(d))
            interactions.append(dict(split=split,system=system,episodes=len(d),mean=d.mean(),median=d.median(),
                q25=d.quantile(.25),q75=d.quantile(.75),positive=(d>1e-10).mean(),tied=(d.abs()<=1e-10).mean(),
                negative=(d< -1e-10).mean(),top_count=top,top_net_share=d.nlargest(top).sum()/d.sum()))
    pd.DataFrame(matched).to_csv(OUT/"matched_absolute_costs.csv",index=False)
    pd.DataFrame(interactions).to_csv(OUT/"interaction_distribution.csv",index=False)


def calibration():
    from wuppertal_score import features
    dev,test=[pd.read_csv(OUT/f"wuppertal_{s}_events.csv.gz") for s in ("dev","test")]
    assert len(test)==test.cell.nunique()
    rows=[]
    for missing in [None]+sorted(dev.cell.unique()):
        train=dev if missing is None else dev[dev.cell!=missing]
        errors={}
        for layout in ("pooled","rest","cross"):
            for fresh in (False,True):
                model=make_pipeline(StandardScaler(),Ridge(alpha=.001))
                model.fit(features(train,layout,fresh),train.target-train.anchor)
                predictions=model.predict(features(test,layout,fresh))
                mae=1000*np.abs(predictions-(test.target-test.anchor)).mean()
                errors[f"{layout}_{'fresh' if fresh else 'blind'}"]=mae
        before=errors["rest_blind"]-errors["cross_blind"]
        after=errors["rest_fresh"]-errors["cross_fresh"]
        rows.append(dict(omitted_cell="all_retained" if missing is None else str(missing),
                         train_events=len(train),history_before=before,history_after=after,
                         increase_mV=after-before,**errors))
    table=pd.DataFrame(rows)
    original=pd.read_csv(OUT/"wuppertal_effects.csv")
    full=original[(original.metric=="mae_mV")&(original.contrast=="attenuation")].iloc[0]
    np.testing.assert_allclose(table.iloc[0].increase_mV,-full.estimate)
    table.to_csv(OUT/"wuppertal_refits.csv",index=False)


if __name__=="__main__":
    innovation()
    signed_response()
    cost_distributions()
    import sys
    if "--fluid-suite" not in sys.argv:
        calibration()
