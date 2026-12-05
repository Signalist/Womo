"""Price the least sufficient coordinate set with exact primal and dual checks."""
import argparse
import csv
from fractions import Fraction
from itertools import combinations
import json
from math import lcm

import numpy as np
from scipy.optimize import linprog

from cutoff_audit import visible_choice
from decision_share import CONFIG, RESULTS, simulation, weather
from native_swap_audit import field_forecasts, velocity


def integer_panel(public, f, y):
    # All inputs are finite IEEE numbers. Use a common binary denominator for exact comparisons.
    parts = [float(x).as_integer_ratio() for x in np.r_[public,f.ravel(),y]]
    unit = max(d for _,d in parts)
    exact = [a*(unit//d) for a,d in parts]
    menu = len(public)
    stop = menu+f.size
    forecasts = [exact[start:start+menu] for start in range(menu,stop,menu)]
    return exact[:menu],forecasts,exact[stop:]


def covering(public, f, y, p, j, num, den):
    constraints = []
    for k in range(len(public)):
        if k==j:
            continue  # The self inequality is implied by the comparison with p.
        base = den*(public[p]-public[j])-num*(public[p]-public[k])
        evidence = []
        for line,z in zip(f,y,strict=True):
            span = abs(line[p]-line[k])
            floor = min(num*span-den*abs(line[p]-line[j]),(den-num)*span-den*abs(line[k]-line[j]))
            at_z = (den-num)*abs(line[p]-z)+num*abs(line[k]-z)-den*abs(line[j]-z)
            base += floor
            evidence.append(at_z-floor)
        assert min(evidence)>=0
        if base<0:
            need = -base
            if sum(evidence)<need:
                return None
            constraints.append((need,[min(a,need) for a in evidence]))
    return constraints


def cover_bounds(constraints, m):
    if constraints is None:
        return m+1,m+1
    if not constraints:
        return 0,0
    if len(constraints)==1:
        need, row = constraints[0]
        paid = 0
        for k, val in enumerate(sorted(row,reverse=True),1):
            paid += val
            if paid >= need:
                return k,k
    matrix = [[x/need for x in row] for need,row in constraints]
    result = linprog(np.ones(m), A_ub=-np.asarray(matrix), b_ub=-np.ones(len(matrix)),
                     bounds=(0,1),method="highs-ds")
    if not result.success:
        raise RuntimeError(result.message)
    # The optimizer proposes numbers. Exact rational dual and integer primal witnesses certify the bracket.
    multipliers = [Fraction(max(0.,float(-mu)))/need for mu,(need,_) in
                   zip(result.ineqlin.marginals,constraints,strict=True)]
    unit = lcm(*(v.denominator for v in multipliers))
    coeff = [int(v*unit) for v in multipliers]
    dual = sum(c*need for c,(need,_) in zip(coeff,constraints,strict=True))
    for i in range(m):
        shadow = sum(c*row[i] for c,(_,row) in zip(coeff,constraints,strict=True))
        dual -= max(0,shadow-unit)
    lower = max(0,-(-dual//unit))
    chosen = set(np.flatnonzero(result.x>0).tolist())
    def feasible(ids):
        return all(sum(row[i] for i in ids)>=need for need,row in constraints)
    if not feasible(chosen):
        chosen = set(range(m))
    for i in sorted(chosen,key=lambda i:result.x[i]):
        if feasible(chosen-{i}):
            chosen.remove(i)
    upper = len(chosen)
    assert lower<=upper<=lower+len(constraints)-1, (lower,upper)
    return lower,upper


def bounds_for_panel(public,f,y):
    public, forecasts, truth = integer_panel(public,f,y)
    p = public.index(min(public))
    answers = []
    for num,den in ((9,10),(1,1)):
        choices = [cover_bounds(covering(public,forecasts,truth,p,j,num,den),len(y))
                   for j in range(len(public))]
        answers.extend(min(v) for v in zip(*choices))
    return answers


def panels(domain):
    if domain in ("weather","burgers","reaction"):
        if domain=="weather":
            error,f,y,*_ = weather("decision_share_weather.json")
        else:
            error,f,y,*_ = simulation(domain,("burgers","reaction").index(domain))
        channels = 3 if domain=="weather" else 1
        _,priority,_,public = visible_choice(error,channels,error.shape[1]+f.shape[1])
        ledger = np.genfromtxt(RESULTS/f"decision_share_{domain}.csv",delimiter=",",names=True)
        brute = np.column_stack((ledger["price_share"],ledger["price_exact"]))
        return public,f,y,priority,len(y)//(32 if domain=="weather" else 4),brute
    seen = np.zeros((8,8,2),bool)
    seen[1::4,1::4] = True
    seen = seen.ravel()
    parts = []
    for row in json.loads((CONFIG/"scalar_fields.json").read_text()):
        if row["dataset"]==domain:
            f,y = field_forecasts(velocity(row))
            f,y = f.reshape(-1,128,3),y.reshape(-1,128)
            _,priority,_,public = visible_choice(abs(f[:,seen]-y[:,seen,None]),2,128)
            parts.append((public,f[:,~seen],y[:,~seen],priority))
    public,f,y,priority = [np.concatenate(v) for v in zip(*parts,strict=True)]
    return public,f,y,priority,len(y)//64,None


def partition_checks():
    rng = np.random.default_rng(991238)
    for _ in range(100):
        n = int(rng.integers(2,7))
        items = rng.integers(1,15,size=n).tolist()
        possible = any(2*sum(group)==sum(items) for k in range(n+1) for group in combinations(items,k))
        a = items+[0]*n
        M = max(a)+1
        f = [[0,x,M-x] for x in a]
        actual = [0]*(2*n)
        for num,den in ((9,10),(1,1)):
            instance = covering([0]*3,f,actual,0,0,num,den)
            def sufficient(subset):
                return all(sum(row[i] for i in subset)>=need for need,row in instance)
            price = next(k for k in range(n,2*n+1) if any(sufficient(s) for s in combinations(range(2*n),k)))
            assert (price<=n)==possible
            lower,upper = cover_bounds(instance,2*n)
            assert lower<=price<=upper<=lower+1
    print("100 partition reductions at both shares match enumeration",flush=True)


def run(name):
    public,f,y,priority,b,brute = panels(name)
    ranks = np.argsort(-priority,kind="stable")[:b]
    records = np.array([bounds_for_panel(public[i],f[i],y[i]) for i in ranks])
    if brute is not None:
        exact = brute[ranks]
        assert np.all((records[:,::2]<=exact)&(exact<=records[:,1::2]))
    summary = dict(ranks=b, scalars=f.shape[1], mean_share_bracket=records[:,:2].mean(0).tolist(),
                   mean_exact_bracket=records[:,2:].mean(0).tolist(),
                   collapsed_share=int(np.sum(records[:,0]==records[:,1])),
                   collapsed_exact=int(np.sum(records[:,2]==records[:,3])),
                   brute_force_compared=brute is not None)
    with (RESULTS/f"decision_price_{name}.csv").open("w",newline="") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(["window","share_lower","share_upper","exact_lower","exact_upper"])
        writer.writerows(np.column_stack((ranks,records)))
    (RESULTS/f"decision_price_{name}.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(name,summary,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain",choices=("check","weather","burgers","reaction","shear_flow","planetswe"))
    domain = parser.parse_args().domain
    if domain=="check":
        partition_checks()
    else:
        run(domain)
