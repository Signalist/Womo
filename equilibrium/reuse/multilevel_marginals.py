"""Finite-alphabet threshold contrasts with all proper marginals equal."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import comb
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, vstack

from pair_exact import header, loss, pressure_by_assembly
from saigup_inlet import ROOT
from saigup_layout_transfer import write_rows

SIZES = (2, 4, 6)
ALPHABETS = (2, 3, 4, 6, 8)


def constraints(n, levels):
    states = list(combinations_with_replacement(range(levels), n))
    projection = {s: i for i, s in enumerate(combinations_with_replacement(range(levels), n-1))}
    rows, columns, entries = [], [], []
    for i, x in enumerate(states):
        for j, count in Counter(x[:k]+x[k+1:] for k in range(n)).items():
            rows.append(projection[j])
            columns.append(i)
            entries.append(count)
    a = coo_matrix((entries, (rows, columns)), shape=(len(projection), len(states))).tocsc()
    norm = coo_matrix(np.ones((1, len(states))))
    zero = norm.copy()
    zero.data.fill(0)
    matrix = vstack((hstack((a,-a)), hstack((norm,zero)), hstack((zero,norm))), format="csc")
    rhs = np.r_[np.zeros(len(projection)), 1, 1]
    return states, matrix, rhs


def strip_proper_marginals(residual, largest, n):
    """Project signed exchangeable mass off all proper marginals."""
    result = Counter()
    for dropped in range(n+1):
        sign = (-1)**dropped*comb(n,dropped)
        for s,w in residual.items():
            result[s+(largest,)*dropped] += sign*w
        if dropped == n:
            break
        next_residual = Counter()
        for s,w in residual.items():
            for k in range(len(s)):
                next_residual[s[:k]+s[k+1:]] += w/len(s)
        residual = next_residual
    return result


def projected_signed_mass(states, first, second):
    """Remove every proper marginal by replacing dropped coordinates at the top level."""
    residual = {s: p-q for s,p,q in zip(states,first,second,strict=True) if p!=q}
    result = strip_proper_marginals(residual, states[-1][-1], len(states[0]))
    assert sum(result.values()) == 0
    total = sum(w for w in result.values() if w>0)
    assert total > 0
    return [max(result[s],0)/total for s in states] + [max(-result[s],0)/total for s in states]


def reconstruct(states, matrix, rhs, approximate):
    rows = matrix.tocsr()

    def feasible(x):
        return all(sum(int(c)*x[j] for c, j in zip(
            rows.data[lo:hi], rows.indices[lo:hi], strict=True)) == int(target)
            for lo, hi, target in zip(rows.indptr[:-1], rows.indptr[1:], rhs, strict=True))

    simple = [F(float(a)).limit_denominator(10**9) for a in approximate]
    if feasible(simple):
        return simple, False
    size = len(states)
    denominator = 10**14
    rounded = [F(round(float(a)*denominator), denominator) for a in approximate]
    corrected = projected_signed_mass(states, rounded[:size], rounded[size:])
    assert feasible(corrected)
    return corrected, True


def solve(n, levels):
    states, matrix, rhs = constraints(n, levels)
    masses = np.array([sum(x) for x in states])
    best = None
    trials = []
    for cutoff in range(n*(levels-1)//2+1):
        accept = masses <= cutoff
        objective = np.r_[-accept.astype(int), accept.astype(int)]
        answer = linprog(objective, A_eq=matrix, b_eq=rhs, bounds=(0, None), method="highs")
        assert answer.success
        gap = -answer.fun
        trials.append((n, levels, cutoff, gap))
        if best is None or gap > best[0]+1e-10:
            best = gap, cutoff, objective, answer
    gap, cutoff, objective, answer = best
    x, corrected = reconstruct(states, matrix, rhs, answer.x)
    p = sum(-int(a)*x for a, x in zip(objective, x, strict=True))
    assert all(a >= 0 for a in x) and abs(float(p)-gap) < 2e-6
    first, second = x[:len(states)], x[len(states):]
    # Recover and verify a dual certificate where the floating solution permits it.
    dual = [F(float(a)).limit_denominator(10**7) for a in answer.eqlin.marginals]
    dual_ok = sum(dual[-2:]) == -p
    if dual_ok:
        for i, bound in enumerate(objective):
            a = matrix.getcol(i)
            dual_ok = sum(int(c)*dual[j] for c, j in zip(a.data,a.indices,strict=True)) <= int(bound)
            if not dual_ok:
                break
    return trials, {
        "ports": n, "levels": levels, "cutoff": cutoff, "gap": str(p), "dual_exact": bool(dual_ok), "primal_projected": corrected,
        "passing_heavier": [(s,str(a)) for s,a in zip(states,first,strict=True) if a],
        "passing_lighter": [(s,str(a)) for s,a in zip(states,second,strict=True) if a],
    }


def hydraulic(witness, out):
    """Realize each pressure score as a genuine compatible-report decision."""
    assert (witness["ports"], witness["levels"]) == (4,3)
    ports = 16
    t, step = F(401,399), F(1,32*ports)
    low = F(1,ports)-step
    x, d = 2*t*low, t*step
    cutoff = witness["cutoff"]
    bound = 2*loss(x) + (cutoff+F(1,2))*d*x*(2+x)/(1+x)**2
    cap = 1/(1-bound)
    choose = (0,1),(2,3)
    rows = []
    for a in product(range(3), repeat=4):
        q = [low+j*step for j in a]
        q += [F(2,ports)-v for v in q] + [F(1,ports)]*8
        assert sum(q) == 1 and header(q,1) < cap
        masses = [sum(q[j] for j in group) for group in choose]
        worst = sum(loss(t*z) for z in masses)
        assert (worst <= bound) == (sum(a) <= cutoff)
        if sum(a) <= cutoff:
            continue
        extreme = [F(0)]*ports
        extreme[1], extreme[2] = (t*z for z in masses)
        extreme[-1] = 1-sum(extreme)
        positive = [(p+999999*q)/10**6 for p,q in zip(q,extreme,strict=True)]
        error = (t-1)/(t+1)
        for group, mass in zip(choose,masses,strict=True):
            alt = sum(positive[j] for j in group)
            assert abs((1+error)*mass-alt) <= error*alt
        assert header(q,1) < cap < header(positive,1)
        pressure_by_assembly(q,1)
        pressure_by_assembly(positive,1)
        rows.append(("".join(map(str,a)), str(cap), str(header(q,1)), str(header(positive,1))))
    write_rows(out/"multilevel-marginals-pressure.csv", "word cap pass_pressure fail_pressure", rows)


def run(out):
    trials, witnesses = [], []
    for n, levels in product(SIZES, ALPHABETS):
        runs, witness = solve(n,levels)
        trials.extend(runs)
        witnesses.append(witness)
        print(n, levels, witness["cutoff"], round(float(F(witness["gap"])), 9), witness["dual_exact"], flush=True)
    hydraulic(next(r for r in witnesses if (r["ports"],r["levels"])==(4,3)), out)
    write_rows(out/"multilevel-marginals.csv", "ports levels threshold optimized_gap", trials)
    (out/"multilevel-marginals-witnesses.json").write_text(json.dumps(witnesses, separators=(",",":"))+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT)
    run(p.parse_args().output)
