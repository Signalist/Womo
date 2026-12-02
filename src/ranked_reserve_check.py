"""Replay primary ranks independently and check exact discrete tail endpoints."""
from fractions import Fraction
from math import comb
from pathlib import Path
import json

import numpy as np
from scipy.stats import hypergeom

from native_realized_check import raw_scores
from native_realized_certificate import upper_total
from native_swap_check import field_labels
from ranked_reserve import ALPHA, CONFIG, DOMAINS, RESULT


def cdf_numerator(n, paid, total, x):
    low = max(0, paid - (n-total))
    high = min(x, paid, total)
    if high < low:
        return 0
    mass = comb(total, high) * comb(n-total, paid-high)
    acc = mass
    for j in range(high, low, -1):
        mass = mass*j*(n-total-paid+j) // ((total-j+1)*(paid-j+1))
        acc += mass
    return acc


def exact_endpoint(n, paid, x, u, reciprocal):
    mass = comb(n, paid)
    assert reciprocal*cdf_numerator(n, paid, u, x) > mass
    assert u == n or reciprocal*cdf_numerator(n, paid, u+1, x) <= mass


def finite_check():
    cases = 0
    for n in range(4, 21, 4):
        b = n//4
        for s in range(1, b+1):
            core = b-s
            m = n-core
            mass = comb(m, s)
            upper = [upper_total(m, s, x, ALPHA) for x in range(s+1)]
            for x,u in enumerate(upper):
                exact_endpoint(m, s, x, u, 60)
            for h in range(core+1):
                for omitted in range(s+1):
                    for outside in range(n-b+1):
                        total = omitted+outside
                        oracle = min(b,h+total)
                        if not oracle:
                            continue
                        missed = 0
                        for x in range(max(0,s+total-m),min(s,total)+1):
                            ways = comb(total,x)*comb(m-total,s-x)
                            den = min(b,h+upper[x])
                            cert = Fraction(h+x,den) if den else Fraction(1)
                            actual = Fraction(h+x,oracle)
                            if actual < cert:
                                missed += ways
                            direct = Fraction(h+omitted,oracle)
                            assert (direct-cert)*oracle <= s+max(0,upper[x]-total)
                        assert 60*missed <= mass
                        cases += 1
    return cases


def replay(name, index, scores, error, row):
    b = row["budget"]
    n = 4*b
    order = np.argsort(scores[:n], kind="stable")
    permutation = np.random.default_rng(381942+index).permutation(n)
    positions = np.empty(n, int)
    positions[permutation] = np.arange(n)
    oracle = min(b,int(error[:n].sum()))
    proposed = int(error[order[:b]].sum())
    assert (oracle,proposed) == (row["oracle"],row["direct"])
    for method,policy in row["policies"].items():
        if method == "direct":
            continue
        s = policy["reserve"]
        if method.startswith("prefix"):
            core,tail = order[:b-s],order[b-s:]
            bought = tail[np.argsort(positions[tail])[:s]]
            h,x = int(error[core].sum()),int(error[bought].sum())
            assert policy["upper"][0] == h
            exact_endpoint(len(tail),s,x,policy["upper"][1],60)
        else:
            inside,outside = order[:b],order[b:]
            paid_in = inside[np.argsort(positions[inside])[:b-s]]
            paid_out = outside[np.argsort(positions[outside])[:s]]
            h,x = int(error[paid_in].sum()),int(error[paid_out].sum())
            exact_endpoint(b,b-s,h,policy["upper"][0],120)
            exact_endpoint(n-b,s,x,policy["upper"][1],120)
        assert [h,x] == policy["hits"]
        assert policy["corrected"] == h+x
        assert policy["certificate"] == (h+x)/min(b,sum(policy["upper"]))
    # After outcome release, integrate over the possible random samples.
    primary = row["policies"]["prefix_derived"]
    s = primary["reserve"]
    core,tail = order[:b-s],order[b-s:]
    h,k,m = int(error[core].sum()),int(error[tail].sum()),len(tail)
    feasible = np.arange(max(0,s+k-m),min(s,k)+1)
    probabilities = hypergeom.pmf(feasible,m,k,s)
    assert abs(probabilities.sum()-1) < 1e-10
    success = []
    for x in feasible:
        u = upper_total(m,s,int(x),ALPHA)
        success.append(2*(h+x) >= min(b,h+u) and 10*(h+x) >= 9*proposed)
    return dict(core_count=h,remaining_count=k,gate_probability=float(probabilities[success].sum()))


def main():
    evidence = json.loads(RESULT.read_text())
    records = json.loads((CONFIG/"ranked_weather.json").read_text())
    fields = json.loads((CONFIG/"ranked_fields.json").read_text())
    result = {"small_population_checks":finite_check()}
    for index,name in enumerate(DOMAINS):
        scores,error = raw_scores(records,2023)[:2] if index==0 else field_labels(fields,name)
        result[name] = replay(name,index,scores,error,evidence[name])
    Path("results/icml/ranked_reserve_check.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
