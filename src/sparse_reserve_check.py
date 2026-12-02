"""Independently replay sparse audits, then vary purchases on fixed archives."""
from fractions import Fraction
from itertools import combinations
from math import comb
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import hypergeom

from native_paid_bounds import first_true
from native_realized_check import raw_scores
from native_swap_check import field_labels
from ranked_reserve_check import exact_endpoint
from sparse_purchase import audit_ranking
from sparse_reserve import CONFIG, DOMAINS, RESULT, endpoint, sparse_size


def diagnose(scores, error, index, record):
    b = record["budget"]
    n = 4*b
    u = b//4
    hsize = b//2
    ranked = np.argsort(scores[:n], kind="stable")[:b]
    rng = np.random.default_rng(671409+index)
    partial = np.r_[ranked[:hsize],rng.permutation(ranked[hsize:])]
    random_priority = np.empty(n,int)
    random_priority[rng.permutation(n)] = np.arange(n)
    pilot_hits = int(error[partial[:b-u]].sum())
    assert record["pilot_hits"] == pilot_hits
    # Census totals below are used only to validate outputs and simulate new purchases.
    top = int(error[ranked[:hsize]].sum())
    direct = int(error[ranked].sum())
    total = int(error[:n].sum())
    assert (direct,min(b,total)) == (record["direct"],record["oracle"])
    rng = np.random.default_rng(673115+index)
    draws = 20000
    result = {}
    for name,p in record["policies"].items():
        if name == "direct":
            assert p["corrected"] == direct
            continue
        s = p["reserve"]
        order = partial if name in ("adaptive","shuffled_dense") else ranked
        core = order[:b-s]
        available = np.setdiff1d(np.arange(n),core)
        paid_tail = available[np.argsort(random_priority[available])[:s]]
        h,x = int(error[core].sum()),int(error[paid_tail].sum())
        assert (h,x)==(p["core_hits"],p["tail_hits"])
        upper = endpoint(3*b+s,s,x)
        exact_endpoint(3*b+s,s,x,upper,60)
        assert p["denominator_upper"]==min(b,h+upper)
        assert p["certificate"]==(h+x)/min(b,h+upper)
        if name == "adaptive":
            assert s==sparse_size(b,pilot_hits)
            low = direct-top
            reads = b-hsize-u
            hit = rng.hypergeometric(low,b-hsize-low,reads,size=draws)
            ss = np.array([sparse_size(b,int(top+v)) for v in hit])
            omitted = rng.hypergeometric(low-hit,u-low+hit,ss)
            core_hits = direct-omitted
        elif name == "shuffled_dense":
            ss = np.full(draws,s)
            low = direct-top
            assert b-s >= hsize
            core_hits = direct-rng.hypergeometric(low,b-hsize-low,s,size=draws)
        else:
            ss = np.full(draws,s)
            core_hits = np.full(draws,h)
        k = total-core_hits
        x = rng.hypergeometric(k,3*b+ss-k,ss)
        values,idx=np.unique(np.column_stack((ss,x)),axis=0,return_inverse=True)
        ups=np.array([endpoint(3*b+int(s),int(s),int(hit)) for s,hit in values])
        den = np.minimum(b,core_hits+ups[idx])
        corrected = core_hits+x
        bounds = corrected/den
        passed = (2*corrected>=den)&(10*corrected>=9*direct)
        result[name] = dict(mean_certificate=float(bounds.mean()),
                            mcse=float(bounds.std(ddof=1)/np.sqrt(draws)),
                            mean_retention=float(corrected.mean()/direct),
                            gate_probability=float(passed.mean()))
    return dict(top_half_errors=top,proposal_errors=direct,all_errors=total,repetitions=draws,
                repeated_purchases=result)


def enumerate_coverage():
    # Work in strata: all top positions, lower proposal and outside. Also vary a
    # reserve after an odd pilot count, so tiny archives exercise data dependence.
    checks = 0
    for b in (4,8,9):
        t,u = b//2,b//4
        m = b-t
        for top in range(t+1):
            for lower in range(m+1):
                for outside in range(3*b+1):
                    total = top+lower+outside
                    if not total:
                        continue
                    for stress in (False,True):
                        failure=Fraction(0)
                        for y in range(max(0,lower-u),min(lower,m-u)+1):
                            pilot_mass=Fraction(comb(lower,y)*comb(m-lower,m-u-y),comb(m,u))
                            s = 1+(top+y)%u if stress else sparse_size(b,top+y)
                            left=lower-y
                            for z in range(max(0,s+left-u),min(left,s)+1):
                                lost_mass=Fraction(comb(left,z)*comb(u-left,s-z),comb(u,s))
                                h=top+lower-z
                                k=outside+z
                                for x in range(max(0,k-3*b),min(s,k)+1):
                                    upper=endpoint(3*b+s,s,x)
                                    den=min(b,h+upper)
                                    bound=Fraction(h+x,den) if den else Fraction(1)
                                    if bound>Fraction(h+x,min(b,total)):
                                        chance=Fraction(comb(k,x)*comb(3*b+s-k,s-x),comb(3*b+s,s))
                                        failure+=pilot_mass*lost_mass*chance
                        assert failure<=Fraction(1,60)
                        checks+=1
    return checks


def zero_hit_threshold():
    previous=json.loads(Path("results/icml/ranked_reserve.json").read_text())["shear_flow"]
    primary=previous["policies"]["prefix_derived"]
    h=primary["hits"][0]
    assert primary["hits"][1]==0
    m=3*previous["budget"]+primary["reserve"]
    limits={}
    for target in (Fraction(1,2),Fraction(7,10),Fraction(9,10)):
        k=int(h*(1/target-1))
        def ruled_out(s):
            return 60*comb(m-k-1,s)<=comb(m,s)
        s=first_true(0,m,ruled_out)
        assert ruled_out(s) and not ruled_out(s-1)
        limits[str(target)]=s
    return dict(core_hits=h,tail_windows=m,zero_hit_samples=limits)


def clean_tail_games():
    checked = 0
    for m in range(3,9):
        for s in range(1,m):
            choices = [set(v) for v in combinations(range(m),s)]
            for k in range(1,m+1):
                # z_S is the joint mass of an all-zero path buying S and certifying.
                alternatives = list(combinations(range(m),k))
                rows = [[int(c.isdisjoint(t)) for c in choices] for t in alternatives]
                rows.append([1]*len(choices))
                lp = linprog(-np.ones(len(choices)), A_ub=rows,
                             b_ub=[1/60]*len(alternatives)+[1],bounds=(0,None),method="highs")
                miss = Fraction(comb(m-k,s),comb(m,s))
                predicted = min(1,Fraction(1,60)/miss) if miss else 1
                assert lp.success and abs(-lp.fun-float(predicted))<1e-8
                checked += 1
    return checked


def stress_check(rows):
    verified = {}
    for r in rows:
        b,d = r["budget"],r["errors"]
        assert sparse_size(b,d) == b//4
        if b>256:
            continue
        for design in ("adaptive","ranked_dense"):
            s = int(r[design]["mean_reserve"])
            expected = 0.
            for k in range(d+1):
                omitted = (hypergeom.pmf(k,b//2,d,s) if design=="adaptive"
                           else float(k==min(s,d)))
                if not omitted:
                    continue
                for x in range(k+1):
                    h = d-k
                    cert = (h+x)/min(b,h+endpoint(3*b+s,s,x))
                    expected += omitted*hypergeom.pmf(x,3*b+s,k,s)*(1-cert)
            assert abs(expected-r[design]["mean_shortfall"])<=5*r[design]["mcse"]
            verified[f"{design}_{b}"] = float(expected)
    return verified


def purchase_interface():
    examples = []
    for n,b in ((19,7),(40,9),(205,128),(1025,1024),(8096,1024)):
        for mode in ("none","ranked","scattered"):
            labels = np.arange(n)<(0 if mode=="none" else b)
            if mode=="scattered":
                labels = np.arange(n)%7==0
            queries = []
            def read(ids):
                queries.extend(ids.tolist())
                return labels[ids]
            paid,report = audit_ranking(np.arange(b),n,read,np.random.default_rng(521))
            assert np.array_equal(queries,paid) and len(set(queries))==b
            assert report["corrected"]==int(labels[paid].sum())
            s,x,h = (report[k] for k in ("reserve","tail_hits","core_hits"))
            u = endpoint(n-b+s,s,x)
            exact_endpoint(n-b+s,s,x,u,60)
            assert report["denominator_upper"]==min(b,h+u)
            examples.append((n,b,mode))
    return len(examples)


def main():
    result=json.loads(RESULT.read_text())
    weather=json.loads((CONFIG/"sparse_weather.json").read_text())
    fields=json.loads((CONFIG/"sparse_fields.json").read_text())
    verified={"causal_purchase_checks":purchase_interface(),"finite_coverage_cases":enumerate_coverage(),"zero_hit_design":zero_hit_threshold(),
              "clean_tail_games":clean_tail_games(),"exact_stress_means":stress_check(result["stress"])}
    for i,name in enumerate(DOMAINS):
        score,error=raw_scores(weather,2022)[:2] if i==0 else field_labels(fields,name)
        verified[name]=diagnose(score,error,i,result[name])
    Path("results/icml/sparse_reserve_check.json").write_text(json.dumps(verified,indent=2)+"\n")


if __name__=="__main__":
    main()
