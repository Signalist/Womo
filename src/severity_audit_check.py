"""Check fractional top-B arithmetic and independently reconstruct paid windows."""
import csv
from itertools import combinations_with_replacement, product
from math import comb, isclose, log
from pathlib import Path
import json

import numpy as np
from scipy.special import rel_entr

from native_paid_bounds import ERR_TOL
from severity_audit import ALPHA, DOMAINS, kl_upper, upper_oracle, refined_upper_oracle

RESULTS = Path("results/icml")


def by_threshold(b,core,sample,m):
    """Integrate the capped count exactly between consecutive score breaks."""
    points = sorted(set(np.r_[0.,1.,core,sample]))
    return sum((right-left)*min(b,np.count_nonzero(core>=right)
               +m/len(sample)*np.count_nonzero(sample>=right))
               for left,right in zip(points,points[1:]))


def check_design(name,index,target,confirmation):
    report_prefix = "severity_confirm" if confirmation else "severity"
    seed = (907310 if confirmation else 907210)+index
    with (RESULTS/f"{report_prefix}_{name}_windows.csv").open(newline="") as stream:
        ledger = list(csv.DictReader(stream))
    raw = np.array([float(r["uncapped"]) for r in ledger])
    utility = np.array([float(r["severity"]) for r in ledger])
    grades = raw>ERR_TOL
    n = len(utility)
    b = n//4
    proposal = np.array(sorted(range(n),key=lambda i:(float(ledger[i]["priority"]),i))[:b])
    rng = np.random.default_rng(seed)
    order = np.r_[proposal[:b//2],rng.permutation(proposal[b//2:])]
    lottery_order = np.empty(n,int)
    lottery_order[rng.permutation(n)] = np.arange(n)
    optimum = float(sum(sorted(utility,reverse=True)[:b]))
    assert isclose(optimum,target["oracle"],rel_tol=1e-12)
    cases = {}
    for name,weights in (("severity",utility),("count",grades)):
        record = target["policies"][name]
        h = float(weights[order[:b-b//4]].sum())
        assert isclose(h,record["pilot"],rel_tol=1e-13)
        reserve = min(b//4,int(np.ceil(b*(log(1/float(ALPHA))/(1+h))**(1/3))))
        assert reserve==record["reserve"]
        core = order[:b-reserve]
        remainder = np.setdiff1d(np.arange(n),core)
        draw = remainder[np.argsort(lottery_order[remainder])[:reserve]]
        paid = np.r_[core,draw]
        assert len(paid)==len(set(paid))==b
        actual = np.flatnonzero([int(row[f"paid_{name}"]) for row in ledger])
        assert np.array_equal(np.sort(paid),actual)
        center = by_threshold(b,utility[core],utility[draw],len(remainder))
        assert isclose(center,record["oracle_center"],rel_tol=1e-12)
        assert isclose(record["corrected"],float(sum(utility[paid])),rel_tol=1e-12)
        if confirmation:
            khat = utility[draw].sum()/reserve
            kt = (record["kl_mass_upper"]-utility[core].sum())/len(remainder)
            if record["kl_mass_upper"]<b and kt<1:
                assert isclose(rel_entr(khat,kt)+rel_entr(1-khat,1-kt),
                               log(2/float(ALPHA))/reserve,rel_tol=1e-9,abs_tol=1e-13)
            assert record["refined_upper"]==min(record["integral_split_upper"],record["kl_mass_upper"])
            assert record["refined_upper"]+1e-10>=optimum
        else:
            assert record["upper"]+1e-10>=optimum
        cases[name] = dict(reserve=reserve,weighted_capture=float(sum(utility[paid])/optimum),
                           count_capture=float(grades[paid].sum()/min(b,grades.sum())))
        if not np.any(utility[draw]):
            tail_size = len(remainder)
            normalizer = comb(tail_size,reserve)
            maximum = 0
            while 60*comb(tail_size-maximum-1,reserve)>normalizer:
                maximum += 1
            worst = sum(sorted([*utility[core],*[1.]*maximum],reverse=True)[:b])
            cases[name]["exact_zero_hit_certificate"] = float(utility[core].sum()/worst)
            cases[name]["exact_zero_hit_count_limit"] = maximum
    return cases


def finite_control():
    grades = (0.,.25,.6,1.)
    designs,nontrivial = 0,0
    for s in (1,3,7,16):
        tail_size = 24
        n,b = 30,10
        core = np.array([0.,.1,.2,.4,.65,.7])
        for counts in combinations_with_replacement(range(9),3):
            totals = np.array([tail_size-sum(counts),*counts])
            truth = np.sort(np.r_[core,np.repeat(grades,totals)])[-b:].sum()
            failures = [0,0,0]
            for count in product(*(range(min(s,num)+1) for num in totals)):
                if sum(count)!=s:
                    continue
                sample = np.repeat(grades,count)
                if s<16:
                    assert isclose(by_threshold(b,core,sample,tail_size),
                                   upper_oracle(n,b,core,sample)["oracle_center"],abs_tol=1e-10)
                upper = upper_oracle(n,b,core,sample)["upper"]
                refined = refined_upper_oracle(n,b,core,sample)["refined_upper"]
                p = kl_upper(float(sample.mean()),s,ALPHA/2)
                ways = int(np.prod([comb(int(c),x) for c,x in zip(totals,count)],dtype=np.int64))
                failures[0] += ways*(upper<truth-1e-12)
                failures[1] += ways*(refined<truth-1e-12)
                failures[2] += ways*(p<totals@np.array(grades)/tail_size-1e-12)
                nontrivial += refined<b-1e-10
            assert max(failures[:2])*60<=comb(tail_size,s)
            assert failures[2]*120<=comb(tail_size,s)
            designs += 1
    return dict(graded_composition_designs=designs,nontrivial_refined_endpoints=nontrivial)


def main():
    control = finite_control()
    check = {}
    for confirmation,filename in ((False,"severity_audit"),(True,"severity_confirmation")):
        targets = json.loads((RESULTS/f"{filename}.json").read_text())
        check[filename] = {k:check_design(k,i,targets[k],confirmation)
                           for i,k in enumerate(DOMAINS)}
    (RESULTS/"severity_audit_check.json").write_text(json.dumps(dict(finite=control,archives=check),indent=2)+"\n")


if __name__=="__main__":
    main()
