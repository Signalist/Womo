"""Recompute paid endpoints and construct indistinguishable forecast archives."""
from itertools import combinations
import json
from math import comb, exp, log
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy
from scipy.stats import hypergeom

RESULTS = Path("results/icml")
ALPHA = 1 / 60
LEVELS = (.005, .01, .02, .05, .1, .2, .4, .6, .8, 1.)


def bernoulli_limit(mean, size):
    if mean == 1:
        return 1.
    target = -log(ALPHA) / size

    def residual(candidate):
        return (xlogy(mean, mean/candidate) + xlogy(1-mean, (1-mean)/(1-candidate)) - target)

    return brentq(residual, max(mean, np.finfo(float).tiny), np.nextafter(1., 0.))


def check_receipt(rows, summary, seed):
    n, b, s, t = (summary[key] for key in ("n", "budget", "reserve", "cutoff"))
    assert n == len(rows) and s == b//4
    ranks = np.asarray(sorted(range(n), key=lambda i: (-rows["priority"][i],i)))
    core, tail = ranks[:b-s], ranks[b-s:]
    y, lower, upper = (rows[key] for key in ("gain", "low", "high"))
    assert ((lower <= y+1e-11) & (y <= upper+1e-11)).all()
    assert np.array_equal(np.flatnonzero(rows["core"]), np.sort(core))
    oracle = float(np.sort(y)[-b:].sum())
    np.testing.assert_allclose(oracle, summary["oracle"], atol=1e-11)

    def limit(cutoff, prob, draw):
        low = np.maximum(lower[tail] - cutoff, 0)
        high = np.maximum(upper[tail] - cutoff, 0)
        residual_range = max(((hi-lo)/p for lo,hi,p in zip(low,high,prob,strict=True) if p),default=0.)
        center = b*cutoff + np.maximum(y[core]-cutoff,0).sum() + low.sum()
        if residual_range:
            marks = (np.maximum(y[tail[draw]]-cutoff,0)-low[draw])/(prob[draw]*residual_range)
            mean = float(np.clip(marks.mean(),0,1))
            center += residual_range*bernoulli_limit(mean,len(draw))
        return min(b,float(center))

    for mode, prefix, threshold, offset in (("cutoff_measurement","cutoff",t,0),
                                            ("original_width","full",0.,100),
                                            ("uniform","uniform",t,200)):
        rng = np.random.default_rng(seed+offset)
        if mode == "uniform":
            prob = np.full(len(tail),1/len(tail))
            draw = rng.choice(len(tail), size=s, replace=False)
        else:
            weight = np.maximum(upper[tail]-threshold,0) - np.maximum(lower[tail]-threshold,0)
            total = float(weight.sum())
            prob = weight/total if total else weight
            draw = rng.choice(len(tail),size=s,p=prob) if total else np.empty(0,int)
        selected = set(tail[draw])
        for index in tail:
            if len(selected) == s:
                break
            selected.add(index)
        paid = np.r_[core,list(sorted(selected))]
        assert len(paid) == len(set(paid)) == b
        assert np.array_equal(np.sort(paid), np.flatnonzero(rows[f"{prefix}_paid"]))
        assert np.array_equal(rows[f"{prefix}_draw"], np.bincount(tail[draw],minlength=n))
        known = upper.copy()
        known[paid] = y[paid]
        deterministic = float(np.sort(known)[-b:].sum())
        endpoint = min(deterministic, limit(threshold,prob,draw))
        obtained = float(y[paid].sum())
        recorded = summary[mode]
        np.testing.assert_allclose([obtained, endpoint, deterministic, obtained/endpoint if endpoint else 1.],
                                   [recorded[k] for k in ("obtained","upper","deterministic_upper","certificate")],
                                   atol=2e-8, rtol=1e-11)
        if mode == "original_width":
            np.testing.assert_allclose(recorded["cutoff_upper_on_same_draws"],min(deterministic,limit(t,prob,draw)),
                                       atol=2e-8, rtol=1e-11)
    return b


def exact_miss_check():
    cases = 0
    for pool in range(2,9):
        ids = tuple(range(pool))
        for changed in range(1,pool):
            alternatives = [set(c) for c in combinations(ids,changed)]
            for reads in range(pool+1):
                q = set(ids[:reads])
                missed = sum(not q.intersection(c) for c in alternatives)
                assert missed == comb(pool-reads,changed)
                np.testing.assert_allclose(missed/len(alternatives), hypergeom.pmf(0,pool,changed,reads),atol=1e-14)
                cases += 1
    return cases


def witness(rows, b, reads, numerator_limit, tau, allowed):
    """One valid witness family, selected after scoring using only a frozen grid for reporting."""
    y, upper = rows["gain"], rows["high"]
    order = np.sort(y)[::-1]
    sums = np.r_[0., np.cumsum(order)]
    candidates = []
    for level in LEVELS:
        pool = int(np.count_nonzero(allowed & (y==0) & (upper>=level)))
        if not pool:
            continue
        counts = np.arange(min(pool,b)+1)
        adversarial = np.maximum.accumulate(level*counts+sums[b-counts])
        viable = np.flatnonzero(tau*adversarial > numerator_limit+1e-11)
        if not len(viable):
            continue
        j = int(viable[0])
        log_miss = float(hypergeom.logpmf(0,pool,j,min(reads,pool)))
        candidates.append((log_miss, level, pool, j, float(adversarial[j])))
    if not candidates:
        return None
    log_miss, level, pool, j, adversarial = max(candidates)
    probability = exp(min(0., log(ALPHA)-log_miss))
    checks = 0
    if j>0:
        lo,hi = 0,pool
        while lo<hi:
            middle = (lo+hi)//2
            miss = hypergeom.logpmf(0,pool,j,middle)
            if miss<=log(2*ALPHA):
                hi = middle
            else:
                lo = middle+1
        checks = lo
    return dict(certificate_target=tau,read_budget=reads,numerator_upper=numerator_limit,raised_utility=level,
                candidate_windows=pool,changed_windows=j,alternative_oracle=adversarial,miss_probability=exp(log_miss),
                max_certification_probability=probability,
                min_reads_for_half_power_with_same_oracle_and_numerator_bound=checks)


def main():
    summaries = json.loads((RESULTS/"cutoff_audit.json").read_text())
    domains = {}
    for i,(name,summary) in enumerate(summaries.items()):
        data = np.genfromtxt(RESULTS/f"cutoff_{name}_windows.csv",delimiter=",",names=True)
        b = check_receipt(data,summary,618420+i)
        core = data["core"].astype(bool)
        s, y = summary["reserve"], data["gain"]
        upper = float(y[core].sum()+np.sort(y[~core])[-s:].sum())
        domains[name] = dict(verified_paid_windows_per_design=b, half_oracle_any_policy=witness(
            data,b,b,float(np.sort(y)[-b:].sum()),.5,np.ones(len(data),bool)),
            half_oracle_common_core=witness(data,b,s,upper,.5,~core))
    report = dict(exact_hypergeometric_checks=exact_miss_check(),domains=domains)
    (RESULTS/"cutoff_audit_check.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({name: row['half_oracle_any_policy']['max_certification_probability'] if row['half_oracle_any_policy'] else None
                      for name,row in domains.items()}))


if __name__ == "__main__":
    main()
