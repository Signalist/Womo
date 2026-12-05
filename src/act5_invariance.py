"""Evaluate the exact price of canceling a whole ACT5 booking on its public context."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from act5_acquisition import OUT, ROOT, fetch_record, issued, public_terms
from act5_screen import order
from forecast_invariance import Schedule, upper_margin, winners


def run(phase,mirror):
    manifest=json.loads((ROOT/f"configs/icml/act5_{phase}.json").read_text())
    rows=[]
    exceptions=[]
    for name,entry in manifest["records"].items():
        volts=fetch_record(name,manifest,mirror,frames=entry.get("frames",500))
        for t in range(0,len(volts)-15,16):
            menu=issued(volts[t:t+8])
            common_readings=volts[t+8,:7]
            public=public_terms(menu,common_readings)
            for count in range(1,5):
                bundle,j,_=order(count,public)
                p,_,hidden,base,floor,_=public
                fixed=base-floor[bundle].sum(axis=0)
                schedule=Schedule(hidden[bundle],p)
                status,witness=schedule.certificate(fixed,0)
                old,_=upper_margin(fixed,schedule.upper[0],j)
                examples=[-1,-1]
                if witness:
                    examples=[v if isinstance(v,int) else -2 for v in witness]
                if -2 in examples or status=="unresolved":
                    exceptions.append(dict(record=name,start=t,cap=count,witnesses=witness))
                # Only now open the booked values and later measurements.
                obs=volts[t+8,7:].reshape(6,-1)[bundle]
                actual=int(winners(fixed+sum(schedule.measured(i,y) for i,y in enumerate(obs))))
                assert status!="invariant" or actual==winners(fixed+schedule.coherent[0,0])
                rows.append(dict(record=name,start=t,cap=count,mask=int(sum(1<<int(i) for i in bundle)),
                                 common=j,status=status,old_margin=old,answer1=examples[0],answer2=examples[1],
                                 measured=actual))
    with (OUT/f"act5_invariance_{phase}.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,rows[0],lineterminator="\n");wr.writeheader();wr.writerows(rows)
    result={}
    groups={"pooled":rows}
    if phase=="layout":
        for key,n in (("agar",500),("rectangular",100)):
            groups[key]=[r for r in rows if manifest["records"][r["record"]]["frames"]==n]
    for key,group in groups.items():
        result[key]={}
        for cap in range(1,5):
            matches=[r for r in group if r["cap"]==cap]
            counts=Counter(r["status"] for r in matches)
            extra=sum(r["status"]=="invariant" and r["old_margin"]<=0 for r in matches)
            result[key][str(cap)]=dict(windows=len(matches),counts=dict(counts),additional_invariant=extra,
                                       old_strict=sum(r["old_margin"]>0 for r in matches),
                                       measured_changes=sum(r["common"]!=r["measured"] for r in matches),
                                       tie_bound_only=sum(r["old_margin"]==0 and r["status"]=="invariant" for r in matches),
                                       optional_patterns_saved=4*cap*counts["invariant"],
                                       total_patterns_before=len(matches)*(255+4*cap))
    dest=OUT/f"act5_invariance_{phase}.json"
    dest.write_text(json.dumps(dict(groups=result,exceptions=exceptions),indent=2)+"\n")
    print(phase,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("screen","layout"))
    p.add_argument("--mirror",type=Path)
    args=p.parse_args()
    run(args.phase,args.mirror)
