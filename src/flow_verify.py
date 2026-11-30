"""Compare a fresh external-forecast rerun to the distributed scores and native-control replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from wake_stats import OUT


def compare(clean,prefix,filename,keys):
    original,fresh=[pd.read_csv(folder/filename).sort_values(keys).reset_index(drop=True)
                    for folder in (OUT,clean/OUT)]
    pd.testing.assert_frame_equal(original[keys],fresh[keys],check_exact=True)
    pd.testing.assert_frame_equal(original[["count"]],fresh[["count"]],check_exact=True)
    energy=["energy_u","energy_v"] if prefix=="wake" else ["energy"]
    np.testing.assert_array_equal(original[energy].values,fresh[energy].values)
    diffs=[]
    for column in ("sse_u","sse_v"):
        # Scores per scalar component have half of the total observations.
        a,b=[np.sqrt(2*x[column]/x["count"]) for x in (original,fresh)]
        diffs.append(float(np.max(abs(a-b))))
    assert max(diffs)<1e-6
    a,b=[pd.read_csv(folder/(prefix+"_contrasts.csv")) for folder in (OUT,clean/OUT)]
    np.testing.assert_array_equal(a.contrast,b.contrast)
    x,y=[v.select_dtypes("number").to_numpy() for v in (a,b)]
    np.testing.assert_allclose(x,y,atol=1e-7,rtol=0)
    return dict(rows=len(original),max_component_rmse_difference=max(diffs),
                max_primary_summary_difference=float(np.max(abs(x-y))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("clean",type=Path,help="Fresh project root containing results/icml")
    clean=p.parse_args().clean
    report=dict(wake=compare(clean,"wake","wake_windows.csv.gz",["re","start","model","policy"]),
                convection=compare(clean,"buoyancy","buoyancy_trajectories.csv",["log_ra","trajectory","model","policy"]))
    replay=json.loads((OUT/"hydro_replay.json").read_text())
    report["hydrogym"]=dict(native_scored_steps=sum(r["steps"] for r in replay),
                            max_native_value_difference=max(r["max_native"] for r in replay),
                            max_numpy_actor_difference=max(r["max_numpy_actor"] for r in replay))
    assert report["hydrogym"]["native_scored_steps"]==1836
    (OUT/"flow_reproduction.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
