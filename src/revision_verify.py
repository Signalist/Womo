"""Compare recomputed summaries, replanned action records and independently fitted GRUs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from matched_control import OUT
from pendulum_model import FIT, SEEDS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(quick, pde, pendulum, refits):
    summaries=("innovation_effects.csv","innovation_response_effects.csv","wuppertal_refits.csv",
               "interaction_distribution.csv","matched_absolute_costs.csv","pendulum_effects.csv","revision_replay.json")
    for filename in summaries:
        assert digest(OUT/filename)==digest(quick/OUT/filename),filename
    simulations={}
    for filename,directory in (("innovation_fresh",pde),("innovation_original",pde),("pendulum_control",pendulum)):
        path=OUT/(filename+".csv.gz")
        a,b=pd.read_csv(path),pd.read_csv(directory/path)
        keys=[k for k in ("system","split","seed","id","layout","policy") if k in a]
        a,b=[v.sort_values(keys).reset_index(drop=True) for v in (a,b)]
        assert not np.array_equal(a.peak_ms,b.peak_ms),filename
        compared=[c for c in a if c not in ("peak_ms","boundary_ms")]
        pd.testing.assert_frame_equal(a[compared],b[compared],check_exact=True)
        simulations[filename]=len(a)
    for seed in SEEDS:
        old,new=FIT/str(seed),refits/str(seed)
        for f in ("best.pt","curve.csv"):
            assert digest(old/f)==digest(new/f),(seed,f)
    a=pd.read_csv(OUT/"innovation_response.csv.gz")
    b=pd.read_csv(pde/OUT/"innovation_response.csv.gz")
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    record=dict(matched_summaries=list(summaries),identical_replanned_rows=simulations,
                identical_response_rows=len(a),identical_new_fit_hashes=len(SEEDS),
                identical_numeric_training_epochs=60*len(SEEDS))
    (OUT/"revision_clean_replay.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("quick","pde","pendulum","refits"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    verify(args.quick,args.pde,args.pendulum,args.refits)
