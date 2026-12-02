"""Verify a realized paid batch against the best equally large margin stratum."""
import argparse
from fractions import Fraction
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from native_paid_bounds import ERR_TOL, archive_windows, first_true, keys

SOURCE = Path("configs/icml/native_realized_certificate_sources.json")
RESULT = Path("results/icml/native_realized_certificate.json")
TAIL = .025


def upper_total(size, paid, hits, tail=TAIL):
    if not paid:
        return size
    return first_true(hits, size-paid+hits+1,
                      lambda k: hypergeom.cdf(hits, size, k, paid) <= tail) - 1


def controls():
    endpoints = populations = 0
    tail = Fraction(1,40)
    for size in range(1,13):
        for paid in range(size+1):
            mass = comb(size, paid)
            uppers = []
            for hits in range(paid+1):
                feasible = []
                for total in range(hits, size-paid+hits+1):
                    exact_tail = sum(comb(total,k)*comb(size-total,paid-k)
                                     for k in range(hits+1) if k<=total and paid-k<=size-total)
                    if exact_tail*tail.denominator > mass*tail.numerator:
                        feasible.append(total)
                endpoint = upper_total(size, paid, hits)
                assert endpoint == max(feasible)
                uppers.append(endpoint)
                endpoints += 1
            for total in range(size+1):
                missed = sum(comb(total,k)*comb(size-total,paid-k)
                             for k,u in enumerate(uppers) if u<total and k<=total and paid-k<=size-total)
                assert missed*tail.denominator <= mass*tail.numerator
                populations += 1
    return dict(enumerated_endpoints=endpoints,coverage_checks=populations)


def certify(observed, counts, size):
    hits = [int(np.count_nonzero(values>ERR_TOL)) for values in observed]
    upper = [upper_total(size,n,c) for n,c in zip(counts,hits)]
    corrected = sum(hits)
    return dict(purchases=counts, observed_hits=hits, upper_totals=upper, corrected=corrected,
                certificate=min(1., corrected/max(upper)) if max(upper) else 1.)


def run():
    records = json.loads(SOURCE.read_text())
    expected = [[r,s,year] for year in (2010,2014) for r,s,y in keys() if y==2011]
    assert [r["key"] for r in records] == expected
    result = dict(controls=controls(), years={})
    for year in (2010,2014):
        metadata, confidence, losses = archive_windows(records, year)
        size = len(confidence)//4
        groups = np.argsort(confidence[:4*size], kind="stable").reshape(4,size)
        rng = np.random.default_rng(914132+year)
        order = np.stack([rng.permutation(group) for group in groups])
        policies = {}
        for name, frac in (("audit",.01),("wide",.05),("direct",0.),("uniform",.25)):
            rivals = int(np.ceil(frac*size))
            counts = [size-3*rivals,rivals,rivals,rivals]
            if name=="uniform":
                counts = [size//4 + int(i<size%4) for i in range(4)]
            selections = [idx[:n] for idx,n in zip(order,counts)]
            assert sum(counts)==size
            readings = [losses[idx] for idx in selections]
            policies[name] = certify(readings,counts,size)
            policies[name]["read_excess_sum"] = float(sum(x.sum() for x in readings))
        # Data beyond each policy's purchases enter only in retrospective diagnostics.
        totals = (losses[groups]>ERR_TOL).sum(axis=1)
        available_loss = float(losses[groups].sum())
        for policy in policies.values():
            policy["residual_excess_mse"] = (available_loss-policy.pop("read_excess_sum"))/(4*size)
            policy["best_total_covered"] = bool(max(policy["upper_totals"])>=max(totals))
            policy["realized_ratio"] = policy["corrected"]/int(max(totals)) if max(totals) else None
        audit, wide, direct = (policies[k] for k in ("audit","wide","direct"))
        result["years"][str(year)] = dict(sources=metadata, windows=4*size, excluded_tail=len(losses)-4*size,
                budget=size, group_totals=totals.tolist(), target_frames=18*size, full_target_frames=24*size,
                individual_oracle=int(min(size,totals.sum())), policies=policies,
                exceeds_direct=audit["corrected"]>direct["corrected"],
                passes=bool(4*size>=1000 and audit["certificate"]>=.95
                            and audit["certificate"]>=wide["certificate"]+.05
                            and audit["corrected"]>=.95*direct["corrected"]))
    result["both_pass"]=all(r["passes"] for r in result["years"].values())
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("run","stats"))
    if parser.parse_args().action=="run":
        run()
    result=json.loads(RESULT.read_text())
    for year,data in result["years"].items():
        print(year,{k:v for k,v in data.items() if k!="sources"})
