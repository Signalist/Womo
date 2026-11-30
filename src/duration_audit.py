"""Verify the new frequency scouts and subsequent two-second scores against native Arrow and a fresh run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from forcing_duration import OUT, SCENE, check_windows, field, mask, read, LOCK
from selection_audit import source_check


def audit(other, direct=False):
    if direct:
        from forcing_decision_loss import WINDOWS, FREQUENCY_LOCK, PREFIX
        rows, lock, prefix = read(WINDOWS), FREQUENCY_LOCK, PREFIX
    else:
        rows, lock, prefix = check_windows(), LOCK, "forcing_duration"
    example=source_check(SCENE)
    row=next(r for r in rows if r["sim"]==example["example_sim"])
    file=Path("cache/icml/selection-source")/SCENE/Path(row["file"]).name
    with pa.memory_map(str(file)) as stream:
        table=pa.ipc.open_stream(stream).read_all()
        idx=table["sim_id"].to_pylist().index(row["sim"])
        start=row["start"]
        clock=np.frombuffer(table["t"][idx].as_buffer(),dtype="<f8")
        np.testing.assert_allclose(np.diff(clock[start:start+415]),.005,rtol=0,atol=1e-12)
        for k in ("u","v"):
            whole=np.frombuffer(table[k][idx].as_buffer(),dtype="<f4").reshape(-1,64,128)
            scout,_=field(row,k,0,15)
            np.testing.assert_array_equal(scout,whole[start:start+15])
        length=row.get("future_frames",400)
        future,_=field(row,"v",15,length)
        np.testing.assert_array_equal(future,whole[start+15:start+15+length])
        orig=pd.read_csv(OUT/f"{prefix}_outcomes.csv")
        for n in sorted({5,length}):
            truth=(whole[start+15:start+15+n,~mask(row)].astype(np.float64)**2).mean()
            val=orig[(orig.re==row["re"])&(orig.frequency==float(row["sim"].split("_")[1][:-3]))&(orig.frames==n)]
            np.testing.assert_allclose([truth],val.v2,rtol=1e-12,atol=1e-15)
    assert read(lock)["selected"]==read(other/lock)["selected"]
    for tag,keys in (("scout_hashes",["sim"]),("predictions",["rule","re","frequency"]),
                     ("outcomes",["re","frequency","frames"]),("decisions",["rule","re","frames"])):
        name=f"{prefix}_{tag}.csv"
        a,b=[pd.read_csv(f/name).sort_values(keys).reset_index(drop=True) for f in (OUT,other/OUT)]
        pd.testing.assert_frame_equal(a,b,check_exact=tag!="predictions",rtol=1e-5,atol=1e-10)
    report=dict(whole_shard=example["whole_shard_sha256"],example=row["sim"],verified_scout_frames=15,
                verified_target_frames=length,independent_re=len({r["re"] for r in rows}),independent_source_target_ranges=len(rows),
                identical_frequency_choices=True,identical_full_outcome_scores=True)
    if direct:
        from forcing_decision_loss import LOCK as calibration_lock
        assert read(calibration_lock)["selected"]==read(other/calibration_lock)["selected"]
        report.update(identical_calibration_choices=True, long_duration_re=len({r["re"] for r in rows if r["future_frames"]==400}))
    (OUT/f"{prefix}_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fresh",type=Path)
    p.add_argument("--direct-loss",action="store_true")
    args=p.parse_args()
    audit(args.fresh,args.direct_loss)
