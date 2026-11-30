"""Read raw rows at the published measurement clocks, independently of event extraction."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/icml")
ROOT = Path("data/wuppertal")
FIELDS = ("cross","rest","anchor","fresh","target")


def audit(job):
    split, path, records = job
    # Column positions are independently specified from the release's two schemas.
    current, command, volts = (4,5,11) if split == "dev" else (2,3,9)
    desired = {}
    for rec in records:
        for name in FIELDS:
            ns = int(rec["t_"+name+"_ns"])
            clock = pd.Timestamp(ns).strftime("%d.%m.%Y %H:%M:%S.%f") + str((ns%1000)//100)
            expected = rec["old"] if name=="cross" else (0.0 if name in ("rest","anchor") else rec["new"])
            assert clock not in desired
            desired[clock] = (rec[name],expected,name)
        assert rec["t_cross_ns"] < rec["release_ns"] < rec["t_rest_ns"] < rec["t_anchor_ns"] < rec["onset_ns"] < rec["t_fresh_ns"] < rec["t_target_ns"]
    offsets = []
    seen = set()
    for frame in pd.read_csv(path,skiprows=1,header=None,usecols=[0,current,command,volts],chunksize=450000):
        subset = frame[frame[0].isin(desired)]
        for clock, amp, setpoint, v in subset.itertuples(index=False,name=None):
            assert clock not in seen
            value, target, field = desired[clock]
            assert abs(value-v)<1e-12 and abs(setpoint-target)<1e-10
            offsets.append((field,abs(amp-target)))
            seen.add(clock)
    assert seen==desired.keys()
    return offsets


def main():
    jobs = []
    index = {}
    for split in ("dev","test"):
        data = pd.read_csv(OUT/f"wuppertal_{split}_events.csv.gz")
        by_name = {p.name:p for p in (ROOT/split).rglob("*.csv")}
        for name,d in data.groupby("file"):
            jobs.append((split,by_name[name],d.to_dict("records")))
        index[split] = len(data)
    with ProcessPoolExecutor(6) as pool:
        offsets = [r for block in pool.map(audit,jobs) for r in block]
    a = pd.DataFrame(offsets, columns=["field","abs_measured_minus_command_A"])
    checks = {k:dict(median=float(x.median()),maximum=float(x.max())) for k,x in
              a.groupby("field").abs_measured_minus_command_A}
    (OUT/"wuppertal_audit.json").write_text(json.dumps(dict(events=index,verified_readings=len(a),
                  measured_current_deviation_A=checks),indent=2)+"\n")


if __name__=="__main__":
    main()
