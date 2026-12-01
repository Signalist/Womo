"""Read native velocity bytes independently and reconstruct physical decision costs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
from selection_data import CONFIG,DATASET,fetch,read
from wake_stats import OUT


def menu_check(row,observed,scouts):
    key = row["split"],row["sim"]
    prefix = scouts.loc[key]
    truth = observed.loc[key].sort_index()
    y,x = np.indices((64,128))
    cells = 4*(y%4)+x%4
    mask = cells==row["audit"] if row["split"]=="cal" else cells!=row["phase"]
    size = 4*64*128
    delta = 0.
    for k,offset,n,expected in (
            ("u",0,15,prefix.scout_u),("v",0,15,prefix.scout_v),
            ("u",15,5,truth.u_hash.iloc[0]),("v",15,1000,truth.v_hash.iloc[0])):
        origin = row[k+"_origin"]+size*(row["start"]+offset)
        raw = fetch(DATASET+row["file"],size*n,(origin,row["file_size"]))
        assert sha256(raw).hexdigest()==expected
        if n==1000:
            values = np.frombuffer(raw,"<f4").reshape(-1,64,128)[:,mask]
            frame_energy = np.einsum("ij,ij->i",values,values,dtype="float64")/values.shape[1]
            delta = max(abs(frame_energy[:frames].mean()-v) for frames,v in truth.cost.items())
    return delta


def fsi_check(r,scores):
    n,h,w = r["shape"]
    for k in ("u","v"):
        origin = r[k+"_origin"]+4*h*w*r["start"]
        raw = fetch(DATASET+r["file"],4*n*h*w,(origin,r["file_size"]))
        assert sha256(raw).hexdigest()==scores.loc[r["sim"],k]
    return 2


def main():
    observed,scouts,fsi = [],[],[]
    for split in ("cal","test"):
        observed.append(pd.read_csv(OUT/f"new_menu_{split}_outcomes.csv").assign(split=split))
        scouts.append(pd.read_csv(OUT/f"new_menu_{split}_scores.csv").assign(split=split))
        fsi.append(pd.read_csv(OUT/f"fsi_{split}.csv"))
    outcomes = pd.concat(observed).set_index(["split","sim","frames"]).sort_index()
    scouts = pd.concat(scouts)[["split","sim","scout_u","scout_v"]].drop_duplicates().set_index(["split","sim"])
    scores = pd.concat(fsi)[["sim","u","v"]].drop_duplicates().set_index("sim")
    assert len(scouts)==60 and len(scores)==len(read(CONFIG/"fsi_windows.json"))
    with ThreadPoolExecutor(6) as pool:
        diffs = list(pool.map(lambda r:menu_check(r,outcomes,scouts),read(CONFIG/"new_menu_windows.json")))
        nch = sum(pool.map(lambda r:fsi_check(r,scores),read(CONFIG/"fsi_windows.json")))
    assert max(diffs)<2e-15
    result = dict(cylinder_cal_test_windows=len(diffs),cylinder_velocity_ranges=4*len(diffs),
                  duration_costs_recomputed=3*len(diffs),maximum_abs_cost_difference=max(diffs),
                  fsi_recordings=len(scores),fsi_velocity_ranges=nch)
    (OUT/"transfer_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


def compare(replay_root):
    files = sorted(p for pattern in ("new_menu_*","fsi_*","switch_horizon_*","transfer_audit.json")
                   for p in OUT.glob(pattern))
    if len(files)<20:
        raise ValueError("A complete reference run is required")
    digests = {}
    for p in files:
        reconstructed = replay_root/"results"/"icml"/p.name
        digest = sha256(p.read_bytes()).hexdigest()
        if sha256(reconstructed.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Replay differs for {p.name}")
        digests[p.name] = digest
    result = dict(matched_files=len(files),sha256=digests,
                  scope="Fresh native velocities, weights, forecasts, pre-outcome decisions, raw costs and summaries on the recorded CPU environment.")
    (OUT/"transfer_reproduction.json").write_text(json.dumps(result,indent=2)+"\n")
    print(len(files),"source-replay files matched")


if __name__=="__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--compare",type=Path)
    args = arg.parse_args()
    if args.compare: compare(args.compare)
    else: main()
