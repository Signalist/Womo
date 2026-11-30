"""Independent sensitivity of the executed decision result to action resolution."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import feedback
from extension_stats import paired
from observer import Physics
from world import SYSTEMS

OUT=Path("results/extension")
def simulate(job):
    sys,ids=job
    phys=Physics(sys)
    cfg=json.load(open("configs/selected.json"))[sys]["joint"]
    rows=[]
    for candidates in (17,65):
        feedback.CANDIDATES=np.linspace(-1,1,candidates)
        for i in ids:
            measurements=feedback.run_episode(sys,int(i),"confirm",phys,cfg,intervals=(1,16))
            for r in measurements:
                r.update(split="grid",candidates=candidates)
                rows.append(r)
    return rows

def summarize(df):
    rows=[]
    for (system,count),d in df.groupby(["system","candidates"]):
        t=d.pivot(index="id",columns=["layout","interval"],values="J")
        dif=t["crossed"]-t["locked"]
        for k in (1,16):
            gain=paired(dif[k],denom=t["locked",k])
            rows.append(dict(system=system,candidates=count,metric="relative_mean_pct",interval=k,
                             ties=float((dif[k]==0).mean()),median_abs_delta=float(dif[k].median()),
                             timeouts=int(d[d.interval==k].timeouts.sum()),**gain))
        rows.append(dict(system=system,candidates=count,metric="interaction_abs",interval=16,
                         **paired(dif[16]-dif[1])))
    return pd.DataFrame(rows)

if __name__=="__main__":
    jobs=[(s,ids) for s in SYSTEMS for ids in np.array_split(np.arange(134000,134384),12)]
    with ProcessPoolExecutor(4) as executor:
        raw=pd.DataFrame(r for batch in executor.map(simulate,jobs) for r in batch)
    assert len(raw)==6144
    raw.to_csv(OUT/"action_grid.csv",index=False)
    summary=summarize(raw)
    summary.to_csv(OUT/"action_grid_summary.csv",index=False)
    print(summary.to_string(index=False))

