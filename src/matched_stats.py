"""Paired estimates, with physical episodes and neural seeds as distinct sampling units."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from matched_control import OUT, SPLITS

DRAWS = 60000
ENDPOINTS = ("feedback_locked_pct","feedback_crossed_pct","attenuation_cost",
             "history_blind_pct","history_observed_pct","feedback_random_pct",
             "random_vs_crossed_blind_pct","random_vs_crossed_observed_pct")


def contrasts(means):
    # Columns: blind, observed for locked, crossed, random, respectively.
    bl,ol,bc,oc,br,orr = np.moveaxis(means,-1,0)
    def pct(a,b):return 100*(a-b)/b
    return np.stack((pct(ol,bl),pct(oc,bc),(oc-ol)-(bc-bl),pct(bc,bl),
                     pct(oc,ol),pct(orr,br),pct(br,bc),pct(orr,oc)),axis=-1)


def estimate(raw, system, source, split, rng):
    d = raw[raw.system==system].copy()
    if "seed" not in d: d["seed"]=0
    p=d.pivot(index=["seed","id"],columns=["layout","policy"],values="J")
    keys=[(l,m) for l in ("locked","crossed","random") for m in ("blind","observed")]
    seeds,ids=sorted(d.seed.unique()),sorted(d.id.unique())
    matrix = p.loc[pd.MultiIndex.from_product([seeds,ids]),keys].to_numpy().reshape(len(seeds),len(ids),6)
    assert np.isfinite(matrix).all()
    point = contrasts(matrix.mean(axis=(0,1)))
    batches=[]
    for start in range(0,DRAWS,250):
        n=min(250,DRAWS-start)
        si=rng.integers(len(seeds),size=(n,len(seeds)))
        ei=rng.integers(len(ids),size=(n,len(ids)))
        sample=matrix[si[:,:,None],ei[:,None,:]].mean(axis=(1,2))
        batches.append(contrasts(sample))
    draws=np.concatenate(batches)
    tail=.05/(2*12)
    bounds=np.quantile(draws,[tail,.025,.975,1-tail],axis=0)
    return [dict(model=source,split=split,system=system,metric=m,episodes=len(ids),seeds=len(seeds),
                 estimate=point[i],lo95=bounds[1,i],hi95=bounds[2,i],
                 lo_family=bounds[0,i] if i<3 else np.nan,hi_family=bounds[3,i] if i<3 else np.nan)
            for i,m in enumerate(ENDPOINTS)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=("physical","neural"))
    args=parser.parse_args()
    rng=np.random.default_rng(713321)
    rows=[];means=[];identities=[]
    for split in ("fd","spectral"):
        prefix="matched" if args.model=="physical" else "neural"
        raw=pd.read_csv(OUT/f"{prefix}_{split}.csv.gz")
        cols=["system","id","layout"]+(["seed"] if "seed" in raw else [])
        assert not raw.duplicated(cols+["policy"]).any()
        wide=raw.pivot(index=cols,columns="policy",values="actions")
        timing=raw.pivot(index=cols,columns="policy",values="timeouts")
        discrepancy=wide.commit!=wide.blind
        # Only non-timed-out runs are subject to the exact suffix identity.
        assert not (discrepancy&(timing.commit==0)&(timing.blind==0)).any()
        identities.append(dict(model=args.model,split=split,paired_words=len(wide),
                        blind_commit_differ=int(discrepancy.sum()),timeouts=int(raw.timeouts.sum()),
                        observed_changed_word=float((wide.blind!=wide.observed).mean())))
        for (s,l,m),d in raw.groupby(["system","layout","policy"]):
            means.append(dict(model=args.model,split=split,system=s,layout=l,policy=m,mean_J=d.J.mean(),
                        mean_energy=d.energy.mean(),mean_terminal=d.terminal.mean(),max_ms=d.peak_ms.max()))
        for s in sorted(raw.system.unique()):
            rows.extend(estimate(raw,s,args.model,split,rng))
            if args.model=="physical":
                start=SPLITS[split][0]
                rows.extend(estimate(raw[raw.id<start+128],s,"physical_matched128",split,rng))
    pd.DataFrame(rows).to_csv(OUT/f"{args.model}_effects.csv",index=False)
    pd.DataFrame(means).to_csv(OUT/f"{args.model}_means.csv",index=False)
    pd.DataFrame(identities).to_csv(OUT/f"{args.model}_identity.csv",index=False)

if __name__=="__main__":main()
