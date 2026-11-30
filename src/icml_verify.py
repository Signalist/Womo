"""Compare numerical results and fitted checkpoints with runs from a clean reviewer export."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/icml")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--quick",type=Path,required=True)
    p.add_argument("--simulate",type=Path,required=True)
    p.add_argument("--fits",type=Path,required=True)
    args=p.parse_args()
    fits=sorted(Path("runs/icml/learned").glob("*/best.pt"))
    assert len(fits)==10
    for trained in fits:
        refit=args.fits/trained.parent.name
        assert sha(trained)==sha(refit/"best.pt")
        originals=pd.read_csv(trained.with_name("curve.csv")).drop(columns="wall_s")
        pd.testing.assert_frame_equal(originals,pd.read_csv(refit/"curve.csv").drop(columns="wall_s"),check_exact=True)
    matches=[]
    for filename in ("physical_effects.csv","neural_effects.csv","estimator_interaction.csv",
                     "wuppertal_cells.csv","wuppertal_effects.csv","matched_audit.json",
                     "aperiodic_audit.json","aperiodic_effects.csv"):
        assert sha(OUT/filename)==sha(args.quick/OUT/filename),filename
        matches.append(filename)
    simulations=[]
    for name in ("matched","neural"):
        for split in ("fd","spectral"):
            path=OUT/f"{name}_{split}.csv.gz"
            original=pd.read_csv(path)
            rebuilt=pd.read_csv(args.simulate/path)
            keys=["system","id","layout","policy"]+(["seed"] if name=="neural" else [])
            a,b=[x.sort_values(keys).reset_index(drop=True) for x in (original,rebuilt)]
            pd.testing.assert_frame_equal(a[keys],b[keys])
            assert not np.array_equal(a.peak_ms, b.peak_ms), "Independent planning was not run"
            exact=a.actions.eq(b.actions)
            deadlines=(a.timeouts+b.timeouts)>0
            unaffected=~deadlines
            pd.testing.assert_frame_equal(a[unaffected].drop(columns="peak_ms"),b[unaffected].drop(columns="peak_ms"),check_exact=True)
            simulations.append(dict(model=name,split=split,rows=len(a),changed_words=int((~exact).sum()),
                                   deadline_rows=int(deadlines.sum()),max_cost_difference=float((a.J-b.J).abs().max())))
    record=dict(rebuilt_checkpoints=len(fits),identical_numeric_epochs=60*len(fits),matched_derived_files=matches,
                regenerated_simulations=simulations)
    (OUT/"clean_replay.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    main()
