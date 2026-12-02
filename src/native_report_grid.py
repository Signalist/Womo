"""Check exact compact raw-value reporting on the two already scored cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from joint_decode_data import read_weather
from native_delayed import model_pair
from native_exchange_physical import REDUCED
from native_report import AUDIT, LOCK, OUT
from native_report_physical import LOCK as PHYSICAL, TABLE as GAS_TABLE, prepare
from native_triplet import BASIS, FIT, MASKS, OLD, geometry, restricted
from ndbc_deployment import ROOT
from twin_native_noise import ARCHIVE, FIT as GAS_FIT, members, series

U16 = np.dtype([("index","<u4"),("raw","<u2",(6,))])
F64 = np.dtype([("index","<u4"),("raw","<f8",(6,))])
assert U16.itemsize==16 and F64.itemsize==52


def pack_exact(data, center, scale, lower):
    n=len(data)
    integers=np.rint(100*(data*scale+center))-lower
    bounded=(integers>=0)&(integers<=65535)
    byte_array=np.empty(data.shape[:2],dtype=U16)
    byte_array["index"]=np.arange(n,dtype=np.uint32)[:,None]
    byte_array["raw"]=np.clip(integers,0,65535).astype(np.uint16)
    decoded=np.frombuffer(byte_array.tobytes(),dtype=U16).reshape(data.shape[:2])
    reconstructed=((decoded["raw"]+lower)/100-center)/scale
    accepted=(bounded & (reconstructed.view(np.uint64)==data.view(np.uint64))).all(axis=2)
    escape=np.empty(int((~accepted).sum()),dtype=F64)
    escape["index"]=byte_array["index"][~accepted]
    escape["raw"]=data[~accepted]
    reconstructed[~accepted]=np.frombuffer(escape.tobytes(),dtype=F64)["raw"]
    np.testing.assert_array_equal(reconstructed.view(np.uint64),data.view(np.uint64))
    return accepted,reconstructed


def run(issued,anchor,target,metric,normalization):
    d=-issued[:,:18] @ BASIS/9
    probabilities,w,_=geometry(d,metric[:18,:18])
    n=len(anchor)
    accepted,received=pack_exact(target[:,MASKS],*normalization)
    contrast=((issued[:,:18]-anchor[:,:18,None])**2).mean(axis=1) @ BASIS
    prefix=anchor[:,MASKS]
    report=np.empty(probabilities.shape,dtype=AUDIT)
    rebuilt=np.empty_like(report)
    report["index"]=rebuilt["index"]=np.arange(n,dtype=np.uint32)[:,None]
    report["score"]=contrast[:,None]+np.einsum("nsi,nsio->nso",target[:,MASKS]-prefix,w)
    rebuilt["score"]=contrast[:,None]+np.einsum("nsi,nsio->nso",received-prefix,w)
    assert report.tobytes()==rebuilt.tobytes()
    return dict(windows=n,possible_frames=n*len(MASKS),exact_uint16_frames=int(accepted.sum()),
                compact_probability=float(np.sum(probabilities*accepted)/n),
                regenerated_audit_frames=n*len(MASKS))


def weather(job):
    group,site,year=job
    fit,old=(json.loads(p.read_text()) for p in (FIT,OLD))
    path=ROOT/f"{site}h{year}.txt.gz"
    record=read_weather(path,group,site,year)
    issued=model_pair(record,fit,old,restricted)
    anchor=issued[:,:,2]+np.asarray(old["moments"]["center"])
    channel=MASKS%3
    grid=tuple(np.asarray(x)[channel] for x in ([8,1013,15],[5,8,4],[0,85000,-8000]))
    return dict(source=f"{site}-{year}",group=group,board="",
                source_sha256=sha256(path.read_bytes()).hexdigest(),
                **run(issued,anchor,record.future,np.asarray(old["moments"]["covariance"]),grid))


def gas(job):
    board,group,path=job
    full,reduced=(json.loads(p.read_text()) for p in (GAS_FIT,REDUCED))
    lock=json.loads(PHYSICAL.read_text())
    indices=lock["early_indices"]+lock["later_indices"]
    metric=np.asarray(full["moments"]["covariance"])[np.ix_(indices,indices)]
    with ZipFile(ARCHIVE) as archive:
        source,_=series(archive,path)
    _,issued,anchor,target=prepare(source,full,reduced,indices)
    channel=MASKS%6
    grid=(np.asarray(full["mean"])[channel],np.asarray(full["std"])[channel],0)
    return dict(source=Path(path).name,group=group,board=board,source_sha256=full["archive_sha256"],
                **run(issued,anchor,target,metric,grid))


def summarize(rows,physical):
    groups=sorted({r["group"] for r in rows})
    if physical:
        weighted=[np.mean([np.mean([float(r["compact_probability"]) for r in rows if r["group"]==g
                                   and int(r["board"])==b]) for b in (3,4,5)]) for g in groups]
    else:
        weighted=[np.mean([float(r["compact_probability"]) for r in rows if r["group"]==g]) for g in groups]
    mass=float(np.mean(weighted))
    return {"windows":sum(int(row["windows"]) for row in rows),
            "possible_frames":sum(int(row["possible_frames"]) for row in rows),
            "exact_uint16_frames":sum(int(row["exact_uint16_frames"]) for row in rows),
            "regenerated_audit_frames":sum(int(row["regenerated_audit_frames"]) for row in rows),
            "compact_probability":mass,"mean_bytes_with_escape":16*mass+52*(1-mass)}


def main():
    targets=json.loads(LOCK.read_text())["members"]
    with (OUT/"native_report_sites.csv").open() as f:
        good_weather={x["source"] for x in csv.DictReader(f) if int(x["windows"])}
    with GAS_TABLE.open() as f:
        good_gas={x["source"] for x in csv.DictReader(f) if int(x["windows"])}
    with ZipFile(ARCHIVE) as archive:
        archive_members=members(archive)
    weather_jobs=[(group,site,year) for group,site,year in targets if f"{site}-{year}" in good_weather]
    gas_jobs=[(b,g,p) for (b,g,_),p in sorted(archive_members.items()) if Path(p).name in good_gas]
    with ProcessPoolExecutor(max_workers=4) as pool:
        first=list(pool.map(weather,weather_jobs))
        second=list(pool.map(gas,gas_jobs))
    payload={"uint16_packet_bytes":16,"float64_escape_packet_bytes":52,
             "weather":summarize(first,False),"physical":summarize(second,True)}
    text=json.dumps(payload,indent=2,allow_nan=False)+"\n"
    (OUT/"native_report_grid.json").write_text(text)
    print(text,end="",flush=True)
    with (OUT/"native_report_grid_sources.csv").open("w",newline="") as stream:
        fields=["domain",*first[0]]
        writer=csv.DictWriter(stream,fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows([dict(domain="weather",**row) for row in first])
        writer.writerows([dict(domain="physical",**row) for row in second])


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
