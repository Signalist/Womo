"""Audit repeated six-pollutant forecasts from a fresh native readout domain."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from joint_decode_data import Record
from joint_decode_experiment import calibrate, regressor
from native_exchange_weather import fit_mapping, model_pair, slices, verify_allocation
from native_menu import probabilities
from native_menu_weather import BASIS, MASKS


PROTOCOL = Path("configs/icml/native_air.md")
PLAN = PROTOCOL.with_suffix(".json")
FIT = PROTOCOL.with_name("native_air_fit.json")
ROOT = Path("data/packet_value/native_air")
ARCHIVE = ROOT/"uci501.zip"
URL = "https://archive.ics.uci.edu/static/public/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality%2Bdata.zip"
OUT = Path("results/icml")
TABLE = OUT/"native_air_panels.csv"
LATER = OUT/"native_air_later.csv"
SUMMARY = OUT/"native_air.json"
COLS = ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3")
TRAIN = ("Aotizhongxin", "Changping", "Dingling")
PILOT = ("Dongsi", "Huairou")
TEST = ("Guanyuan","Gucheng","Nongzhanguan","Shunyi","Tiantan","Wanliu","Wanshouxigong")
DATES = (("2013-03-01","2015-03-01"), ("2015-03-01","2016-03-01"), ("2016-03-01","2017-02-28"))
METRICS = ("independent", "ray", "certified", "conditional")
WIDTHS = (1, 7, 28)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def signature():
    names = ("native_air", "native_exchange", "native_exchange_weather", "native_slack",
             "native_menu", "native_menu_weather", "joint_decode", "joint_decode_experiment")
    return {str(path):sha(path.read_bytes()) for path in
            (PROTOCOL, *(Path("src")/f"{module}.py" for module in names))}


def seal():
    if ARCHIVE.exists():
        raise ValueError("The source is already present.")
    with PLAN.open("x") as stream:
        json.dump({"url":URL, "signature":signature(), "test_stations":TEST, "dates":DATES},stream,indent=2)
        stream.write("\n")


def get_archive():
    assert json.loads(PLAN.read_text())["signature"]==signature()
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(URL, timeout=90) as response:
            payload = response.read()
        with ZipFile(BytesIO(payload)) as archive:
            assert archive.testzip() is None
        temporary=ARCHIVE.with_suffix(".part")
        temporary.write_bytes(payload)
        temporary.replace(ARCHIVE)
    return ARCHIVE.read_bytes()


def station_bytes(payload):
    with ZipFile(BytesIO(payload)) as outer:
        nested = [name for name in outer.namelist() if Path(name).name.startswith("PRSA2017_Data") and name.endswith(".zip")]
        content = outer.read(nested[0]) if len(nested)==1 else payload
    with ZipFile(BytesIO(content)) as archive:
        paths = {}
        for name in archive.namelist():
            match = re.fullmatch(r"PRSA_Data_([A-Za-z]+)_20130301-20170228\.csv",Path(name).name)
            if match:
                paths[match[1]] = archive.read(name)
    assert set(paths) == set(TRAIN+PILOT+TEST)
    return paths


def windows(raw, phase):
    time = ["year","month","day","hour"]
    frame = pd.read_csv(BytesIO(raw),usecols=[*time,*COLS])
    frame.index = pd.to_datetime(frame[time])
    assert not frame.index.has_duplicates
    index = pd.date_range(*DATES[phase],freq="h",inclusive="left")
    values = frame.reindex(index)[list(COLS)].to_numpy(dtype=float).reshape(-1,12,len(COLS))
    keep = np.all(np.isfinite(values)&(values>=0),axis=(1,2))
    return values[keep], index[::12][keep], len(keep)


def examples(raw, clocks, offset, scale):
    v=(raw-offset)/scale
    previous = v[:,5]
    day = 2*np.pi*clocks.dayofyear.to_numpy()/365.25
    hour = 2*np.pi*(clocks.hour.to_numpy()+5)/24
    short = np.column_stack([previous,np.sin(day),np.cos(day),np.sin(hour),np.cos(hour)])
    full = np.column_stack([short,(v[:,:5]-previous[:,None]).reshape(len(v),30)])
    y = np.column_stack([v[:,s:e,g:h].reshape(len(v),9)
                         for s,e in ((6,9),(9,12)) for g,h in ((0,3),(3,6))])
    past = np.tile(np.column_stack([np.tile(previous[:,:3],(1,3)),np.tile(previous[:,3:],(1,3))]),(1,2))
    return Record({},full,past,y)


def limited(record):
    return Record({},record.features[:,:10],record.persistence,record.future)


def fit():
    payload=get_archive()
    bank=station_bytes(payload)
    train=[windows(bank[site],0) for site in TRAIN]
    pilot=[windows(bank[site],1) for site in PILOT]
    prefix=[raw[:,:6] for raw,_,_ in train]
    center=np.mean([x.mean(axis=(0,1)) for x in prefix], axis=0)
    scale=np.sqrt(np.mean([((x-center)**2).mean(axis=(0,1)) for x in prefix],axis=0))
    fitted=[examples(x,t,center,scale) for x,t,_ in train]
    calibration=[examples(x,t,center,scale) for x,t,_ in pilot]
    full=regressor(fitted)
    old={"model":full,"moments":calibrate(calibration,full)}
    new={"reduced_model":regressor([limited(x) for x in fitted])}
    training=[slices(r.future,model_pair(r,new,old,limited),old) for r in calibration]
    locked={"archive_sha256":sha(payload),"member_sha256":{k:sha(v) for k,v in bank.items()},
            "signature":signature(),"center":center.tolist(),"scale":scale.tolist(),"full":old,
            "reduced":new,"mapping":fit_mapping(training),"training_counts":[len(x[0]) for x in train],
            "calibration_counts":[len(x[0]) for x in pilot]}
    with FIT.open("x") as stream:
        json.dump(locked,stream,indent=2,allow_nan=False)
        stream.write("\n")


def regret(cost, scores):
    winner=np.argmin(scores@BASIS.T,axis=-1)
    return np.take_along_axis(cost,winner,axis=1)-cost.min(axis=1)[:,None]


def masked_scores(truth, forecasts, lock):
    cov,real,anchor,residual=slices(truth,forecasts,lock["full"])
    a=real[:,:18].mean(axis=1)
    b=real[:,18:].mean(axis=1)
    a0=anchor[:,:18].mean(axis=1)@BASIS
    b0=anchor[:,18:].mean(axis=1)@BASIS
    D=-forecasts@BASIS/9
    ma=cov[:18,:18]
    p=probabilities(D[:,:18],ma)
    weights, laws, checks=verify_allocation(D[:,:18],p,ma)
    laws=(*laws,laws[-1])
    base=a0[:,None]+np.einsum("njio,nji->njo",weights,residual[:,MASKS])
    updates=[]
    for mask in MASKS:
        C=cov[np.ix_(mask,mask)] + 1e-6*np.trace(cov)/len(cov)*np.eye(len(mask))
        correction=residual[:,mask]@np.linalg.solve(C,cov[mask])
        updates.append((np.einsum("ni,nio->no",correction[:,:18],D[:,:18]),
                        np.einsum("ni,nio->no",correction[:,18:],D[:,18:])))
    conditional=np.asarray(updates).transpose(1,2,0,3)
    audit_error=base-(a@BASIS)[:,None]
    biased=a0[:,None]+conditional[0]-(a@BASIS)[:,None]
    for draw in laws[:3]:
        np.testing.assert_allclose(np.einsum("nj,njo->no",draw,audit_error),0.,atol=1e-10)
    mapping=np.asarray(lock["mapping"])
    mapped=regret(b,b0[:,None]+mapping[0]+base@mapping[1:])
    direct=regret(b,b0[:,None]+conditional[1])
    return laws,(audit_error,audit_error,audit_error,biased),a,(mapped,direct),checks


def panel_risk(law, error, selected):
    p=law[selected]
    e=error[selected]
    means=np.einsum("nj,njo->no",p,e)
    mse=np.einsum("nj,njo,njo->n",p,e,e)
    square_bias=np.sum(means.mean(axis=0)**2)
    var=float(np.sum(mse-(means**2).sum(axis=1))/len(p)**2)
    return square_bias+var, square_bias, var, mse.mean()


def simulated_regret(uniform, law, error, loss, selected):
    probability=np.cumsum(law[selected],axis=-1)[:,:-1]
    indices=(uniform[:,:,None]>probability[None]).sum(axis=2)
    errors=error[selected][np.arange(len(selected))[None],indices].mean(axis=1)
    target=loss[selected].mean(axis=0)
    winner=np.argmin((target@BASIS+errors)@BASIS.T,axis=1)
    return float(np.mean(target[winner]-target.min()))


def test_unit(job):
    site, raw, lock=job
    z,t,scheduled=windows(raw,2)
    r=examples(z,t,np.asarray(lock["center"]),np.asarray(lock["scale"]))
    forecasts=model_pair(r,lock["reduced"],lock["full"],limited)
    laws,errors,truth,(mapped,direct),diag=masked_scores(r.future,forecasts,lock)
    day=(t.normalize()-pd.Timestamp(DATES[2][0])).days.to_numpy()
    rows,later=[],[]
    for width in WIDTHS:
        for start in range(0,364,width):
            selected=np.flatnonzero((day>=start)&(day<start+width))
            row={"site":site,"width":width,"start":start,"cluster":start//28,"windows":len(selected)}
            if len(selected):
                if width==28:
                    rng=np.random.default_rng(291467+100*TEST.index(site)+start//28)
                    uniform=rng.random((4096,len(selected)))
                for name,p,e in zip(METRICS,laws,errors):
                    values=panel_risk(p,e,selected)
                    row.update({f"{stat}_{name}":v for stat,v in zip(("mse","bias","variance","window_mse"),values)})
                    if width==28:
                        row[f"regret_{name}"]=simulated_regret(uniform,p,e,truth,selected)
                if width==28:
                    record={k:row[k] for k in ("site","start","cluster","windows")}
                    for name,p in zip(METRICS[:3],laws[:3]):
                        for stat,values in (("mapped",mapped),("direct",direct)):
                            record[f"{stat}_{name}"]=float(np.einsum("nj,nj->",p[selected],values[selected])/len(selected))
                    later.append(record)
            rows.append(row)
    return rows,later,{"site":site,"windows":len(z),"scheduled":scheduled, **diag}


def groups(frame, width=None):
    if width is not None:
        frame=frame[frame.width==width]
    return frame[frame.windows>0].groupby(["cluster","site"]).mean(numeric_only=True).groupby("cluster").mean()


def summarize(panels,later,checks):
    generator=np.random.default_rng(623731)
    result={"sites":len(checks),"windows":sum(row["windows"] for row in checks),
            "scheduled_windows":sum(row["scheduled"] for row in checks),"panels":{}}
    for width in (28,7,1):
        cluster=groups(panels,width)
        pooled=cluster.mean()
        draws=generator.integers(len(cluster),size=(50_000,len(cluster)))
        report={key: {name:float(pooled[f"{key}_{name}"]) for name in METRICS}
                for key in ("mse","bias","variance","window_mse")}
        report["rmse"]={name:float(np.sqrt(value)) for name,value in report.pop("mse").items()}
        report["rmse_ratio"]={}
        for name in ("independent","ray","conditional"):
            boot=cluster[["mse_certified",f"mse_{name}"]].to_numpy()[draws].mean(axis=1)
            report["rmse_ratio"][name]={
                "ratio":report["rmse"]["certified"]/report["rmse"][name],
                "interval":np.quantile(np.sqrt(boot[:,0]/boot[:,1]),[.025,.975]).tolist(),
                "clusters_improved":int((cluster.mse_certified<cluster[f"mse_{name}"]).sum())}
        if width==28:
            report["batch_regret_simulated"]={name:float(pooled[f"regret_{name}"]) for name in METRICS}
        result["panels"][str(width)]=report
    cluster=groups(later)
    draws=generator.integers(len(cluster),size=(50_000,len(cluster)))
    result["later"]={}
    for policy in ("mapped","direct"):
        fixed={name:float(cluster[f"{policy}_{name}"].mean()) for name in METRICS[:3]}
        interval=np.quantile((cluster[f"{policy}_certified"]-cluster[f"{policy}_independent"]).to_numpy()[draws].mean(axis=1),[.025,.975])
        result["later"][policy]={"regret":fixed,"certified_minus_independent_interval":interval.tolist()}
    for col in ("maximum_variance_ratio","maximum_white_noise_difference","maximum_relative_gap","maximum_lp_iterations"):
        result[col]=max(row[col] for row in checks)
    result["clusters"]=len(cluster)
    result["tested_sites"]=checks
    output=json.dumps(result,indent=2,allow_nan=False)+"\n"
    SUMMARY.write_text(output)
    print(output,end="")


def test():
    locked=json.loads(FIT.read_text())
    payload=get_archive()
    assert locked["signature"]==signature() and locked["archive_sha256"]==sha(payload)
    bank=station_bytes(payload)
    selected=[]
    for site in TEST:
        assert sha(bank[site])==locked["member_sha256"][site]
        selected.append((site,bank[site],locked))
    with ProcessPoolExecutor(max_workers=4) as pool:
        table, later, checks = map(list, zip(*pool.map(test_unit,selected)))
    panels=pd.DataFrame(sum(table,[]))
    future=pd.DataFrame(sum(later,[]))
    panels.to_csv(TABLE,index=False)
    future.to_csv(LATER,index=False)
    (OUT/"native_air_checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    summarize(panels,future,checks)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal","fit","test","stats"))
    command=parser.parse_args().stage
    if command=="seal":
        seal()
    elif command=="fit":
        fit()
    elif command=="test":
        test()
    else:
        summarize(pd.read_csv(TABLE,float_precision="round_trip"),
                  pd.read_csv(LATER,float_precision="round_trip"),
                  json.loads((OUT/"native_air_checks.json").read_text()))
