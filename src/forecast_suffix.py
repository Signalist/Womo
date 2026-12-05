"""Pay for a native verification prefix until every possible suffix issues the same forecast."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from act5_acquisition import DESIGN, OUT, ROOT, contributions, endpoints, fetch_record, issued, missing_floor, public_terms
from act5_screen import order
from decision_share import COLUMNS, FIT, OLD, fetch, forecast, restricted
from forecast_invariance import Schedule, winners
from joint_decode_data import weather_sequence


def price(sched,fixed,read):
    state = fixed.copy()
    length = len(sched.menu)
    for d in range(length+1):
        action = sched.screen(state,d)
        if action is not None:
            return d,action
        state += sched.measured(d,read(d))
    raise AssertionError("A completely observed schedule has a determined action")


def replay(sched,fixed,read):
    # Purchase decisions consume only the callback and do not inspect future availability.
    paid,action=price(sched,fixed,read)
    states=[fixed]
    missing=0
    for i in range(len(sched.menu)):
        y=read(i)
        missing+=int(y is None)
        states.append(states[-1]+sched.measured(i,y))
    prefix=[int(winners(s+sched.missing_floor[i])) for i,s in enumerate(states)]
    assert prefix[-1]==action
    # The previous prefix suffices for a lower bound at every ancestor on the same path.
    lower=0
    sharp=paid
    unknown=0
    for d in range(paid-1,-1,-1):
        status,_=sched.certificate(states[d],d)
        if status=="variable":
            lower=d+1
            break
        if status=="invariant":
            sharp=d
        else:
            unknown+=1
    return dict(paid=paid,lower=lower,upper=sharp,unknown_prefixes=unknown,action=action,
                fixed="".join(map(str,prefix)),missing_scheduled=missing)


def summarize(rows):
    length=rows[0]["length"]
    unit=rows[0]["unit"]
    common=rows[0]["common_cost"]
    n=len(rows)
    raw=length*unit*n
    spent=sum(r["paid"] for r in rows)*unit
    complete=[r for r in rows if np.isfinite(r["mae0"])]
    later=[r for r in rows if np.isfinite(r["mse0"])]
    full=[r["action"] for r in rows]
    stats=[]
    for d in range(length+1):
        prefix=[int(r["fixed"][d]) for r in rows]
        stats.append(dict(native_units_per_window=d*unit, disagreements=sum(a!=b for a,b in zip(prefix,full,strict=True)),
                          current_mae=float(np.mean([r["mae"+r["fixed"][d]] for r in complete])) if complete else None,
                          future_mse=float(np.mean([r["mse"+r["fixed"][d]] for r in later])) if later else None))
    min_matching=next(d for d,s in enumerate(stats) if not s["disagreements"])
    return dict(windows=n,current_scored=len(complete),future_scored=len(later),unavailable_booked=sum(r["missing_scheduled"] for r in rows),
                total_optional_units=raw, purchased_units=spent,
                optional_saving=1-spent/raw, total_saving=(raw-spent)/(raw+common*n),
                depth_counts=dict(sorted(Counter(r["paid"] for r in rows).items())),
                lookahead_minimum_units_lower=unit*sum(r["lower"] for r in rows),
                lookahead_minimum_units_upper=unit*sum(r["upper"] for r in rows),
                proved_earliest=sum(r["paid"]==r["lower"] for r in rows),
                ambiguous_depths=sum(r["lower"]!=r["upper"] for r in rows),
                shortest_empirically_identical_fixed_prefix=min_matching*unit,
                changed_from_cancel=stats[0]["disagreements"],fixed_prefix=stats,
                current_reduction_vs_cancel=(1-stats[-1]["current_mae"]/stats[0]["current_mae"]
                                             if complete and stats[0]["current_mae"] else None),
                future_reduction_vs_cancel=(1-stats[-1]["future_mse"]/stats[0]["future_mse"]
                                            if later and stats[0]["future_mse"] else None))


def act5(phase,mirror):
    m=json.loads((ROOT/f"configs/icml/act5_{phase}.json").read_text())
    rows=[]
    for name,entry in m["records"].items():
        frames=entry.get("frames",500)
        v=fetch_record(name,m,mirror,frames=frames)
        group="frequency" if phase=="screen" else ("agar" if frames==500 else "rectangular")
        for t in range(0,len(v)-15,16):
            f=issued(v[t:t+8])
            public=public_terms(f,v[t+8,:7])
            p,_,hidden,base,floor,_=public
            for cap in (1,2,3,4):
                ids,_,_=order(cap,public)
                fixed=base-floor[ids].sum(axis=0)
                patterns=(7+4*ids[:,None]+np.arange(4)).ravel()
                for unit in (4,1):
                    sched=Schedule(hidden[ids].reshape(-1,32*unit,3),p)
                    def read(i):
                        return v[t+8,patterns[i*unit:(i+1)*unit]].ravel()
                    row=replay(sched,fixed,read)
                    current=abs(f-v[t+8,...,None]).mean(axis=(0,1))/1000
                    future=np.square((f-v[t+12,...,None]).astype(float)*.001).mean(axis=(0,1))
                    row.update(record=name,start=t,group=group,unit=unit,cap=cap,length=len(sched.menu),common_cost=255)
                    for j in range(3):
                        row[f"mae{j}"],row[f"mse{j}"]=current[j],future[j]
                    rows.append(row)
    summary={}
    for group in sorted({r["group"] for r in rows}):
        for cap in (1,2,3,4):
            for unit in (1,4):
                matched=[r for r in rows if (r["group"],r["cap"],r["unit"])==(group,cap,unit)]
                summary[f"{group}/{cap}/{unit}"]=summarize(matched)
    return rows,summary


def weather():
    source=json.loads((ROOT/"configs/icml/suffix_weather.json").read_text())
    fit=json.loads(FIT.read_text())
    old=json.loads(OLD.read_text())
    rows=[]
    sources=[]
    for src in source:
        key=src["key"]
        path=fetch(key)
        assert sha256(path.read_bytes()).hexdigest()==src["sha256"]
        with gzip.open(path,"rt",encoding="ascii") as f:
            cols=f.readline().split()
        if not set(COLUMNS).issubset(cols):
            sources.append(dict(station=key[1],windows=0,reason="absent required column"))
            continue
        rec,issue,valid=weather_sequence(path,*key,initial_hours=5)
        n=len(valid)
        sources.append(dict(station=key[1],windows=n,reason="" if n else "no valid arrival"))
        if not n:
            continue
        fc=np.stack([rec.persistence,forecast(restricted(rec),fit["reduced_model"]),
                     forecast(rec,old["model"])],axis=-1)
        current=np.rint(fc[:,:18]*1e6).astype(np.int64).reshape(n,6,3,3)
        targets=rec.future.reshape(n,9,3)
        for i in range(n):
            forecasts=current[i]
            z=targets[i]
            free=np.rint(z[:2]*1e6).astype(np.int64)
            loss=abs(forecasts[:2]-free[...,None]).sum(axis=(0,1))
            p=int(loss.argmin())
            fixed=contributions(loss[p]-loss,DESIGN)+missing_floor(endpoints(forecasts[5],p),DESIGN)
            sched=Schedule(forecasts[2:5],p,allow_missing=True)
            def read(j):
                return np.rint(z[j+2]*1e6).astype(np.int64) if valid[i,5+j] else None
            row=replay(sched,fixed,read)
            ce=(abs(forecasts-np.rint(z[:6]*1e6).astype(np.int64)[...,None]).mean(axis=(0,1))/1e6
                if valid[i,3:9].all() else np.full(3,np.nan))
            fe=(np.square(fc[i,18:]-z[6:].reshape(-1,1)).mean(axis=0)
                if valid[i,9:12].all() else np.full(3,np.nan))
            row.update(record=key[1],start=issue[i].isoformat(),group="weather",unit=1,cap=3,length=3,common_cost=5)
            for j in range(3):
                row[f"mae{j}"],row[f"mse{j}"]=ce[j],fe[j]
            rows.append(row)
    summary={"pooled":summarize(rows),"sources":sources}
    summary["stations"]={k:summarize([r for r in rows if r["record"]==k]) for k in sorted({r["record"] for r in rows})}
    return rows,summary


def main(phase,mirror):
    rows,summary=weather() if phase=="weather" else act5(phase,mirror)
    with (OUT/f"forecast_suffix_{phase}.csv.gz").open("wb") as stream, gzip.GzipFile(
            filename="",mode="wb",fileobj=stream,mtime=0) as zipped, io.TextIOWrapper(zipped,newline="") as text:
        w=csv.DictWriter(text,rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
    (OUT/f"forecast_suffix_{phase}.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(phase,len(rows),{k:(v["optional_saving"],v["proved_earliest"]) for k,v in summary.items()
                           if isinstance(v,dict) and "optional_saving" in v},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("weather","screen","layout"))
    p.add_argument("--mirror",type=Path)
    args=p.parse_args()
    main(args.phase,args.mirror)
