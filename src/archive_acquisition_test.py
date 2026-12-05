"""Apply the prelocked scalar acquisition to new archives and evaluate all issued decisions."""
import argparse
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json

import numpy as np

from archive_acquisition import purchase
from cutoff_audit import visible_choice
from decision_share import future_interval
from switch_veto import DOMAINS, RESULTS, exact_panel, margin, purchases
from switch_veto_allocation import ceilings, exact_data
from switch_veto_allocation_check import check
from switch_veto_coverage import maximum_gain, sharp_share, terms, witness
from veto_panels import simulation_stream, weather_stream

MODES = ("value","bayes","spread","prior","whole")


def heldout(name):
    if name=="weather":
        return weather_stream(True,manifest_name="acquisition_weather.json")
    return simulation_stream(name,True,first=3840000,site_seed=919610+("burgers","reaction").index(name))


def run(name):
    stream,sources = heldout(name)
    items = {k:[] for k in MODES}
    upper = dict.fromkeys(MODES,Fraction(0))
    actual_gain = dict.fromkeys(MODES,Fraction(0))
    harmed = dict.fromkeys(MODES,0)
    spent = dict.fromkeys(MODES,0)
    oracle = Fraction(0)
    records = []
    raw = []
    budgets = []
    offset = 0
    fieldnames = ["group","epoch","scored","p","future0","future1","future2","direct",
                  "g0","g1","g2"]+[f"{k}_{v}" for k in MODES for v in ("mask","action")]
    for batch in stream:
        n,m,_ = batch.hidden_f.shape
        b = (offset+n)//32-offset//32 if name=="weather" else 16
        budgets.append(m*b)
        err = abs(batch.free_f-batch.free_y[:,:,None])
        p,priority,_,_ = visible_choice(err,3 if name=="weather" else 1,batch.free_f.shape[1]+m)
        order = np.argsort(-np.ptp(batch.hidden_f,axis=2),axis=1,kind="stable")
        rank = np.argsort(-priority,kind="stable")
        choices = {}
        masks = {}
        for key in MODES:
            if key=="whole":
                action,_,paid,_ = purchases(batch,p,rank,order,b*m,True)
            else:
                provisional,paid,action = purchase(batch,b*m,key)
                assert np.array_equal(p,provisional)
            for i in range(n):
                panel = exact_panel(batch.free_f[i],batch.free_y[i],batch.hidden_f[i],paid[i])
                if key!="whole":
                    # Implement the locked maximization exactly, including ties on the binary inputs.
                    action[i] = max(range(3),key=lambda a:margin(panel,p[i],a,1,10))
                if action[i]==p[i]:
                    upper[key] += maximum_gain(panel,p[i])
                else:
                    items[key].append(terms(panel,p[i],action[i]))
            choices[key] = action
            present = np.isfinite(paid)
            masks[key] = present@(1<<np.arange(m))
            spent[key] += int(present.sum())
            assert present.sum()<=b*m
            if key=="value":
                _,_,reference = batch.project(paid)
        # Complete targets may be inspected only after every purchase and forecast decision is fixed.
        truth,y,direct,ok = batch.score(reference)
        raw.append((batch.free_f,batch.free_y,batch.hidden_f,truth))
        for i in range(n):
            panel = exact_panel(batch.free_f[i],batch.free_y[i],batch.hidden_f[i],truth[i])
            losses,_,scale = panel
            gain = [Fraction(losses[p[i]]-v,scale) for v in losses]
            oracle += max(gain)
            for key in MODES:
                v = gain[choices[key][i]]
                actual_gain[key] += v
                harmed[key] += int(v<0)
            records.append([int(batch.group[i]),batch.epoch,int(ok[i]),p[i],*y[i],direct[i],*gain,
                            *(v for k in MODES for v in (masks[k][i],choices[k][i]))])
        offset += n
    ledger = RESULTS/f"archive_acquisition_{name}_test.csv.gz"
    with ledger.open("wb") as f, gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0) as gz, TextIOWrapper(gz) as out:
        writer=csv.writer(out,lineterminator="\n");writer.writerow(fieldnames);writer.writerows(records)
    def column(key,kind):
        j=fieldnames.index(key)
        return np.array([row[j] for row in records],dtype=kind)
    groups=column("group",int); epoch=column("epoch",int); provisional=column("p",int)
    scored=column("scored",bool); ids=np.arange(len(scored))
    future=np.column_stack([column("future"+str(i),float) for i in range(3)])
    actions={key:column(key+"_action",int) for key in MODES}
    loss={key:future[ids,a][scored] for key,a in actions.items()}
    loss["direct"] = column("direct",float)[scored]
    arrays=[np.concatenate(v) for v in zip(*raw,strict=True)]
    ceiling=ceilings(arrays,provisional,epoch,budgets)
    integers,unit=exact_data(arrays)
    for side in ("lower","upper"):
        v,used,digest=check(integers,unit,provisional,epoch,budgets,Fraction(str(ceiling[side])))
        assert v==Fraction(ceiling[side+"_best_surplus"])
        if side=="lower":
            ceiling.update(witness_reads=used,witness_sha256=digest)
    del integers
    modes = {}
    for k in MODES:
        zero_margin=sum(witness(v,Fraction(0))[0] for v in items[k])
        exact = sharp_share(items[k],upper[k])[0] if zero_margin>=0 else None
        share=float(exact) if exact is not None else None
        assert share is None or share<=ceiling["upper"]
        modes[k]=dict(reads=spent[k],sharp=share,exact=str(exact) if exact is not None else None,
                      realized=float(actual_gain[k]/oracle),harmful_current=harmed[k],
                      changes=int(np.sum(actions[k]!=provisional)),future_mse=float(loss[k].mean()))
    comparisons = {}
    for k in ("prior","bayes","spread","whole","direct"):
        reduction=1-loss["value"].mean()/loss[k].mean()
        interval=future_interval(name,groups[scored],loss["value"],loss[k],919650+DOMAINS.index(name))
        comparisons[k]=dict(relative_reduction=float(reduction),interval=interval)
    primary=modes["value"]["sharp"]
    strongest=max(modes[k]["sharp"] or 0. for k in ("bayes","spread","prior"))
    primary_comparison=comparisons["prior"]
    report=dict(windows=len(scored),scored=int(scored.sum()),groups=len(np.unique(groups)),batches=len(budgets),
                source_records=len(sources),modes=modes,best_hindsight=ceiling,compared_with=comparisons,
                fixed_future_mse=future[scored].mean(0).tolist(),direct_future_mse=loss["direct"].mean(),
                exceeds_strongest_by=primary-strongest if primary is not None else None,
                fraction_of_hindsight=[primary/ceiling["upper"],primary/ceiling["lower"]] if primary is not None else None,
                primary_pass=bool(primary is not None and primary>=.20 and primary-strongest>=.05),
                hindsight_half_pass=bool(primary is not None and primary>=.5*ceiling["upper"]),
                future_pass=bool(primary_comparison["relative_reduction"]>=.02 and primary_comparison["interval"][0]>0),
                ledger_sha256=sha256(ledger.read_bytes()).hexdigest())
    (RESULTS/f"archive_acquisition_{name}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if sources:
        (RESULTS/"archive_acquisition_weather_sites.json").write_text(json.dumps(sources,indent=2)+"\n")
    print(name,{k:report[k] for k in ("windows","primary_pass","hindsight_half_pass","future_pass","exceeds_strongest_by")},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("domain",choices=DOMAINS)
    run(parser.parse_args().domain)
