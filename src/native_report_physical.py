"""Replay the fixed byte report on the existing gas sensor board cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from native_exchange_physical import REDUCED, short
from native_exchange_weather import model_pair
from native_report import OUT, query_from_gaps, score_run, summarize
from twin_native_noise import ARCHIVE, FIT, development, digest, example, members, series

LOCK = Path("configs/icml/native_report_physical.json")
TABLE = OUT/"native_report_physical_runs.csv"


def prepare(raw, full, reduced, indices):
    record = example((raw-full["mean"])/full["std"])
    issued=model_pair(record,reduced,full,short)[:,indices]
    ref=issued[:,:,2]+np.asarray(full["moments"]["center"])[indices]
    return record.features,issued,ref,record.future[:,indices]


def worker(job):
    board,group,path,full,reduced,indices,moment,pilot,queries=job
    with ZipFile(ARCHIVE) as archive:
        raw,_=series(archive,path)
    row=dict(board=board,group=group,source=Path(path).name,windows=len(raw),sha256=full["archive_sha256"])
    if not len(raw):
        return dict(**row,exclusion="no complete window")
    features,issued,ref,target=prepare(raw,full,reduced,indices)
    return score_run(row,features,issued,ref,target,moment,pilot,queries)


def test():
    lock=json.loads(LOCK.read_text())
    for p in (REDUCED,FIT):
        assert sha256(p.read_bytes()).hexdigest()==lock["parent_locks"][p.name]
    full,reduced=(json.loads(p.read_text()) for p in (FIT,REDUCED))
    assert digest(ARCHIVE)==full["archive_sha256"]
    indices=lock["early_indices"]+lock["later_indices"]
    moment=np.asarray(full["moments"]["covariance"])[np.ix_(indices,indices)]
    with ZipFile(ARCHIVE) as archive:
        manifest=members(archive)
        sample,_=development(archive,manifest,lock["calibration_board"])
    calibration=[prepare(raw,full,reduced,indices) for raw in sample]
    x=np.concatenate([f[:,:9] for f,_,_,_ in calibration])
    scale=x.std(axis=0)
    r=np.concatenate([y-a for _,_,a,y in calibration])
    pilot=(x/scale,scale,r)
    gap=[]
    for _,issued,_,target in calibration:
        error=((target[:,18:,None]-issued[:,18:])**2).mean(axis=1)
        ranked=np.sort(error,axis=1)
        gap.append(ranked[:,1]-ranked[:,0])
    queries,half_width=query_from_gaps(np.concatenate(gap))
    tasks=[(board,group,path,full,reduced,indices,moment,pilot,queries)
           for (board,group,_),path in sorted(manifest.items()) if board in lock["test_boards"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(worker,tasks))
    with TABLE.open("w",newline="") as stream:
        fields=list(dict.fromkeys(key for row in rows for key in row))
        writer=csv.DictWriter(stream,fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,half_width,physical=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("test","stats"))
    args=parser.parse_args()
    if args.stage=="test":
        test()
    else:
        prior=json.loads((OUT/"native_report_physical.json").read_text())
        with TABLE.open() as stream:
            summarize(list(csv.DictReader(stream)),prior["pilot_query_half_width"],physical=True)
