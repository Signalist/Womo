"""Certify captured severity against the oracle sum of the best B windows."""
import argparse
from fractions import Fraction
import json
from math import expm1, log, log1p, sqrt
from pathlib import Path

import numpy as np

from native_paid_bounds import ERR_TOL, archive_windows
from native_swap_audit import CONFIG, DOMAINS, field_scores, velocity
from sparse_purchase import allocation_orders, endpoint, sparse_size

RESULTS = Path("results/icml")
LOCK = CONFIG/"severity_scales.json"
ALPHA = Fraction(1,60)


def upper_oracle(n, budget, core, sample, alpha=ALPHA):
    """Upper confidence limit after a fixed core and a uniform audit of its tail."""
    tail_size = n-len(core)
    expansion = tail_size/len(sample)
    severity = np.r_[core,sample]
    mass = np.r_[np.ones(len(core)),np.full(len(sample),expansion)]
    order = np.argsort(-severity,kind="stable")
    mass = mass[order]
    occupied = np.cumsum(mass)-mass
    used = np.minimum(mass,np.maximum(budget-occupied,0))
    estimated_oracle = float(used@severity[order])
    estimated_tail = expansion*float(sample.sum())
    k = 4*expansion*log(2/float(alpha))
    radius = (k+sqrt(k*(k+4*estimated_tail)))/2
    return dict(oracle_center=estimated_oracle,expanded_tail=estimated_tail,radius=radius,
                upper=min(budget,estimated_oracle+radius),
                total_only_upper=min(budget,float(core.sum())+estimated_tail+radius))


def kl_upper(mean, sample_count, alpha):
    """Invert the one-sided bounded-population Chernoff inequality."""
    target = log(1/float(alpha))/sample_count
    if mean<=0:
        return -expm1(-target)
    lower,upper = min(1.,mean),1.
    for _ in range(60):
        mid = (lower+upper)/2
        if not lower<mid<upper:
            break
        divergence = mean*log(mean/mid)+(1-mean)*(log1p(-mean)-log1p(-mid))
        if divergence>target:
            upper = mid
        else:
            lower = mid
    return upper


def refined_upper_oracle(n,b,core,sample):
    tail_size = n-len(core)
    integral = upper_oracle(n,b,core,sample,ALPHA/2)["upper"]
    total = min(b,float(core.sum())+tail_size*kl_upper(float(sample.mean()),len(sample),ALPHA/2))
    return dict(integral_split_upper=integral,kl_mass_upper=total,refined_upper=min(integral,total))


def audit(scores,loss,scale,seed,save_rows=False,refine=False):
    b = len(scores)//4
    n = b*4
    loss = np.maximum(loss[:n],0)
    severity = np.where(loss>ERR_TOL,np.minimum(1,loss/scale),0)
    rank = np.argsort(scores[:n],kind="stable")
    proposal = rank[:b]
    oracle = float(np.sort(severity)[-b:].sum())
    raw_oracle = float(np.sort(loss)[-b:].sum())
    positives = loss>ERR_TOL
    count_oracle = min(b,int(positives.sum()))
    order,permutation = allocation_orders(proposal,n,np.random.default_rng(seed))
    pilot = order[:b-b//4]
    result = {}
    choices = {}
    for name,pilot_hits in (("severity",float(severity[pilot].sum())),
                            ("count",int(positives[pilot].sum()))):
        s = sparse_size(b,pilot_hits,ALPHA)
        core = order[:b-s]
        unread = np.ones(n,dtype=bool)
        unread[core] = False
        sample = permutation[unread[permutation]][:s]
        paid = np.r_[core,sample]
        assert len(np.unique(paid))==b
        choices[name] = paid
        interval = upper_oracle(n,b,severity[core],severity[sample])
        h,x = (int(positives[idx].sum()) for idx in (core,sample))
        count_upper = min(b,h+endpoint(n-len(core),s,x,ALPHA))
        corrected = float(severity[paid].sum())
        result[name] = dict(pilot=pilot_hits,reserve=s,corrected=corrected,**interval,
                            fraction=corrected/oracle if oracle else 1.,
                            certificate=corrected/interval["upper"],
                            total_only_certificate=corrected/interval["total_only_upper"],
                            uncapped_fraction=float(loss[paid].sum()/raw_oracle) if raw_oracle else 1.,
                            count_fraction=(h+x)/count_oracle if count_oracle else 1.,
                            count_certificate=(h+x)/count_upper if count_upper else 1.)
        if refine:
            new = refined_upper_oracle(n,b,severity[core],severity[sample])
            result[name].update(new,refined_certificate=corrected/new["refined_upper"])
    direct = float(severity[proposal].sum())
    result["direct"] = dict(corrected=direct,certificate=direct/b,
                            fraction=direct/oracle if oracle else 1.,
                            uncapped_fraction=float(loss[proposal].sum()/raw_oracle) if raw_oracle else 1.,
                            count_fraction=int(positives[proposal].sum())/count_oracle if count_oracle else 1.)
    stats = dict(windows=n,budget=b,oracle=oracle,uncapped_oracle=raw_oracle,count_oracle=count_oracle,
                 clipped_count=int((loss>scale).sum()),positive_count=int(positives.sum()),
                 policies=result,passes=result["severity"]["refined_certificate" if refine else "certificate"]>=.5 and
                 result["severity"]["corrected"]>=.9*direct)
    if save_rows:
        ledger = np.column_stack((scores[:n],loss,severity,
                                  np.isin(np.arange(n),choices["severity"]),
                                  np.isin(np.arange(n),choices["count"])))
        return stats,ledger
    return stats


def cohort(stage):
    if stage=="cal":
        year,tag = 2022,"sparse"
    elif stage=="confirm":
        year,tag = 2016,"severity_confirm"
    else:
        year,tag = 2017,"severity"
    weather = json.loads((CONFIG/f"{tag}_weather.json").read_text())
    meta,scores,loss = archive_windows(weather,year)
    yield "weather",scores,loss,int(sum(bool(r.get("windows")) for r in meta))
    rows = json.loads((CONFIG/f"{tag}_fields.json").read_text())
    for domain in DOMAINS[1:]:
        selected = [r for r in rows if r["dataset"]==domain]
        assert len(selected)==4
        scores,loss = (np.concatenate(v) for v in zip(*(field_scores(velocity(r)) for r in selected)))
        yield domain,scores,loss,len(selected)


def calibrate():
    scales = {}
    for domain,_,loss,_ in cohort("cal"):
        positive = loss[loss>ERR_TOL]
        scales[domain] = float(np.quantile(positive,.95))
    payload = json.dumps(scales,indent=2,allow_nan=False)+"\n"
    if LOCK.exists():
        assert LOCK.read_text()==payload
    LOCK.write_text(payload)
    print(scales,flush=True)


def evaluate():
    thresholds = json.loads(LOCK.read_text())
    outcome = {}
    for index,(domain,score,loss,groups) in enumerate(cohort("test")):
        result,ledger = audit(score,loss,thresholds[domain],907210+index,save_rows=True)
        outcome[domain] = dict(**result,eligible_groups=groups)
        np.savetxt(RESULTS/f"severity_{domain}_windows.csv",ledger,fmt=["%.17g"]*3+["%d"]*2,
                   delimiter=",",header="priority,uncapped,severity,paid_severity,paid_count",comments="")
    cases = []
    for index,b in enumerate((2**12,2**14,2**16,2**18)):
        loss = np.repeat([.45,.30,.25,.20],b)
        cases.append(audit(np.arange(len(loss)),loss,1.,391109+index))
    outcome["dense_control"] = cases
    (RESULTS/"severity_audit.json").write_text(json.dumps(outcome,indent=2,allow_nan=False)+"\n")


def confirm():
    thresholds = json.loads(LOCK.read_text())
    outcomes = {}
    for index,(domain,score,loss,groups) in enumerate(cohort("confirm")):
        result,ledger = audit(score,loss,thresholds[domain],907310+index,save_rows=True,refine=True)
        outcomes[domain] = dict(**result,eligible_groups=groups)
        np.savetxt(RESULTS/f"severity_confirm_{domain}_windows.csv",ledger,fmt=["%.17g"]*3+["%d"]*2,
                   delimiter=",",header="priority,uncapped,severity,paid_severity,paid_count",comments="")
    old = {}
    for index,domain in enumerate(DOMAINS):
        ledger = np.loadtxt(RESULTS/f"severity_{domain}_windows.csv",delimiter=",",skiprows=1)
        old[domain] = audit(ledger[:,0],ledger[:,1],thresholds[domain],907210+index,refine=True)
    outcomes["posthoc_first_round"] = old
    (RESULTS/"severity_confirmation.json").write_text(json.dumps(outcomes,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("fit","test","confirm"))
    args = p.parse_args()
    if args.action=="fit":
        calibrate()
    elif args.action=="test":
        evaluate()
    else:
        confirm()
