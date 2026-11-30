"""Extract timestamped load-rest-load triplets from the public Wuppertal release."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

ROOT = Path("data/wuppertal")
OUT = Path("results/icml")
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def cell_index():
    with zipfile.ZipFile(ROOT / "Batch_List.xlsx") as book:
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    mapping = {}
    for row in sheet.findall(".//s:row", NS)[1:]:
        fields = {c.get("r").rstrip("0123456789"): c.findtext("s:v", namespaces=NS) for c in row}
        if all(fields.get(k) for k in ("A","J","K")):
            key = (int(float(fields["J"])), int(float(fields["K"])))
            if key in mapping:
                raise ValueError(f"Ambiguous device position {key}")
            mapping[key] = int(fields["A"])
    return mapping


def columns(path):
    # The CSV header includes separate comma-delimited unit strings. Data rows do not.
    with path.open(encoding="utf-8-sig") as handle:
        header = [x for x in handle.readline().rstrip().split(",") if not x.startswith(" ")]
    return [header.index(col) for col in ("Time", "Itarget", "U")]


def read_trace(path):
    indices = columns(path)
    chunks = []
    for frame in pd.read_csv(path, header=None, skiprows=1, usecols=indices, chunksize=400000):
        stamps = pd.to_datetime(frame[indices[0]],format="%d.%m.%Y %H:%M:%S.%f").to_numpy("datetime64[ns]").view("int64")
        chunks.append((stamps,frame[indices[1]].to_numpy(float),frame[indices[2]].to_numpy(float)))
    return tuple(np.concatenate(col) for col in zip(*chunks))


def events(job):
    path, batch, cell = job
    stamps, command, voltage = read_trace(path)
    time = (stamps-stamps[0])/1e9
    # Unknown commands and discontinuities break eligible triplets.
    known = np.nan_to_num(command, nan=np.inf)
    gaps = np.diff(time)
    breaks = (gaps <= 0) | (gaps > .04)
    cuts = np.r_[0, np.flatnonzero((known[1:] != known[:-1]) | breaks) + 1, len(time)]
    rows = []
    counts = Counter()
    for start, end, onset, stop in zip(cuts, cuts[1:], cuts[2:], cuts[3:]):
        old, rest, new = command[[start,end,onset]]
        if not (abs(old) >= .5 and abs(rest) <= .1 and abs(new) >= .5):
            continue
        counts["loaded_rest_loaded"] += 1
        if breaks[end-1] or breaks[onset-1]:
            counts["gap"] += 1
            continue
        release, new_start = time[end], time[onset]
        rest_s = new_start-release
        if release-time[start] < 1 or not .25 <= rest_s <= 300 or time[stop-1]-new_start < 1.05:
            counts["duration"] += 1
            continue
        targets = [release-.1, release+.1, new_start-.1, new_start+.1, new_start+1.]
        selected = []
        for t, lo, hi in zip(targets, (start,end,end,onset,onset), (end,onset,onset,stop,stop)):
            local = np.searchsorted(time[lo:hi],t) + lo
            index = min((max(lo, min(hi-1, i)) for i in (local-1,local)),key=lambda i:abs(time[i]-t))
            selected.append(index)
        if not np.all(np.diff(selected)>0) or np.max(np.abs(time[selected]-targets))>.03:
            counts["clock"] += 1
            continue
        if not np.isfinite(voltage[selected]).all():
            counts["missing_voltage"] += 1
            continue
        cross, rest_v, anchor, fresh, target = voltage[selected]
        rows.append(dict(batch=batch,cell=cell,file=path.name,event=int(onset),old=old,new=new,rest_s=rest_s,
                         cross=cross,rest=rest_v,anchor=anchor,fresh=fresh,target=target,
                         release_ns=stamps[end],onset_ns=stamps[onset],
                         **{f"t_{k}_ns":stamps[i] for k,i in zip(("cross","rest","anchor","fresh","target"),selected)}))
    return rows,dict(file=path.name,batch=batch,cell=cell,samples=len(time),eligible=len(rows),**counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("dev","test"))
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    index = cell_index()
    jobs = []
    unresolved = []
    for path in sorted((ROOT / args.split).rglob("*.csv")):
        batch = int(re.fullmatch(r"Batch(\d+)",path.parent.name).group(1))
        position = int(re.search(r"_MCU(\d+)_",path.name).group(1))
        if (batch,position) not in index:
            unresolved.append(dict(file=path.name,batch=batch,position=position,cell=None,
                                   eligible=0,unresolved_device=1))
            continue
        jobs.append((path,batch,index[batch,position]))
    if not jobs:
        raise ValueError("Unpack the selected source archive first")
    assert len({x[2] for x in jobs}) == len(jobs)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(events,jobs))
    OUT.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(row for rows,_ in results for row in rows).to_csv(
        OUT/f"wuppertal_{args.split}_events.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    pd.DataFrame([meta for _,meta in results]+unresolved).fillna({"eligible":0,"unresolved_device":0}).to_csv(OUT/f"wuppertal_{args.split}_files.csv",index=False)
    print(len(jobs), "device files,",sum(len(rows) for rows,_ in results),"eligible events",flush=True)


if __name__ == "__main__":
    main()
