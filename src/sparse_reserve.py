"""Adaptive reserve for unknown finite-archive error counts."""
from math import ceil, isqrt
import json
from pathlib import Path

import numpy as np

from native_paid_bounds import ERR_TOL, archive_windows
from native_swap_audit import CONFIG, DOMAINS, field_scores, velocity
from ranked_reserve import reserve_size
from sparse_purchase import allocation_orders, audit_ranking, endpoint, sparse_size

RESULT = Path("results/icml/sparse_reserve.json")


def audit(scores, losses, index, prefix, full):
    b = len(scores)//4
    assert b >= 4
    n = 4*b
    losses = losses[:n]
    error = losses > ERR_TOL
    ranked = np.argsort(scores[:n], kind="stable")[:b]
    seed = 671409+index
    paid,report = audit_ranking(ranked,n,lambda indices: error[indices],np.random.default_rng(seed))
    pilot_hits = report.pop("pilot_hits")
    shuffled,permutation = allocation_orders(ranked,n,np.random.default_rng(seed))
    policies = {"adaptive":report}
    proposed = int(error[ranked].sum())
    oracle = min(b, int(error.sum()))
    dense = reserve_size(n,b)
    def census(paid, corrected):
        return dict(oracle_fraction=corrected/oracle if oracle else 1.,
                    retention=corrected/proposed if proposed else None,
                    residual_excess_mse=float((losses.sum()-losses[paid].sum())/n))

    report.update(census(paid,report["corrected"]))
    for name,order,s in (("ranked_dense",ranked,dense),("ranked_fixed",ranked,ceil(.08*b)),
                         ("shuffled_dense",shuffled,dense),("direct",ranked,0)):
        core = order[:b-s]
        available = np.ones(n,bool)
        available[core] = False
        sample = permutation[available[permutation]][:s]
        h,x = int(error[core].sum()),int(error[sample].sum())
        denom = min(b,h+endpoint(3*b+s,s,x)) if s else b
        paid = np.r_[core,sample]
        assert len(np.unique(paid)) == b
        policies[name] = dict(reserve=s,core_hits=h,tail_hits=x,denominator_upper=denom,
                              corrected=h+x,certificate=(h+x)/denom if denom else 1.,
                              **census(paid,h+x))
    primary = policies["adaptive"]
    return dict(windows=n,trimmed=len(scores)-n,budget=b,read_sites=n*prefix+b*(full-prefix),
                full_sites=n*full,oracle=oracle,direct=proposed,pilot_hits=pilot_hits,
                passes=bool(primary["corrected"] >= .9*proposed and primary["certificate"] >= .5),
                policies=policies)


def stress():
    results = []
    draws = 20000
    for index,b in enumerate((64,256,1024,4096,16384,65536)):
        d = isqrt(b)
        quarter = b//4
        rng = np.random.default_rng(240318+index)
        dense = reserve_size(4*b,b)
        # All positives are in the lower half of A. The pilot samples half of it.
        pilot = rng.hypergeometric(d,b//2-d,quarter,size=draws)
        sizes = np.array([sparse_size(b,int(h)) for h in pilot])
        omitted = rng.hypergeometric(d-pilot,quarter-d+pilot,sizes)
        row = dict(budget=b,errors=d,draws=draws)
        for name,ss,k in (("adaptive",sizes,omitted),
                          ("ranked_dense",np.full(draws,dense),np.full(draws,min(dense,d)))):
            x = rng.hypergeometric(k,3*b+ss-k,ss)
            cert = np.empty(draws)
            for s,hit in np.unique(np.column_stack((ss,x)),axis=0):
                mask = (ss==s)&(x==hit)
                h = d-k[mask]
                cert[mask] = (h+hit)/np.minimum(b,h+endpoint(3*b+int(s),int(s),int(hit)))
            shortfall = 1-cert
            row[name] = dict(mean_shortfall=float(shortfall.mean()),
                             mcse=float(shortfall.std(ddof=1)/np.sqrt(draws)),
                             mean_reserve=float(np.mean(ss)))
        results.append(row)
    return results


def run():
    manifest = json.loads((CONFIG/"sparse_weather.json").read_text())
    rows = json.loads((CONFIG/"sparse_fields.json").read_text())
    meta,scores,loss = archive_windows(manifest,2022)
    result = {"weather":dict(**audit(scores,loss,0,4,6),eligible_stations=sum(bool(r.get("windows")) for r in meta))}
    for index,domain in enumerate(DOMAINS[1:],1):
        selected = [r for r in rows if r["dataset"]==domain]
        assert len(selected)==4
        scores,loss = (np.concatenate(v) for v in zip(*(field_scores(velocity(r)) for r in selected)))
        result[domain] = audit(scores,loss,index,4,64)
    result["stress"] = stress()
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    run()
