"""Small independent checks of universal allocations under overlapping defects."""
import itertools as it
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
N = 4
ORDERS = list(it.permutations(range(N)))


def exchange(family):
    for a,b in it.product(family, repeat=2):
        for e in a-b:
            if not any((a-{e})|{j} in family for j in b-a):
                return False
    return True


def obstruction(family, n, background_floor=None):
    """Certify that every supported footprint can improve one of two fixed tails."""
    r = len(family[0])
    ground = set(range(n))
    local = set().union(*family)
    for a,b in it.product(family, repeat=2):
        for i in sorted(a-b):
            fixed = a-{i}
            if any(fixed|{j} in family for j in b-a):
                continue
            # Nonlocal indices cannot affect the offending region's intersection counts.
            outside = sorted(ground-local)
            order = outside+sorted(fixed)+sorted(b-fixed)+sorted(local-(fixed|b))
            heavy = [set(order[len(outside)+len(fixed):]),set(order[len(outside)+len(fixed|b):])]
            floor = 12*r if background_floor is None else background_floor
            background = [floor+2*order.index(j) for j in range(n)]
            normalizer = 1+sum(background)
            slope_ratio = Fraction(normalizer-min(background),normalizer-max(background)-1)**2
            assert slope_ratio < Fraction(r,r-1)
            moves = []
            for footprint in family:
                for h,tail_set in enumerate(heavy):
                    candidates = [v for v in family if len(tail_set&v)<len(tail_set&footprint)]
                    if candidates:
                        destination = candidates[0]
                        removed = len((footprint-destination)&tail_set)
                        added = len((destination-footprint)&tail_set)
                        assert added*slope_ratio < removed
                        moves.append([h,sorted(destination)])
                        break
                else:
                    raise AssertionError('no strictly improving switch')
            return dict(pair=[sorted(a),sorted(b),i],tails=[sorted(h) for h in heavy],
                        background=background,ratio=[slope_ratio.numerator,slope_ratio.denominator],
                        moves=moves)
    raise ValueError('family satisfies exchange')


def indicators(family):
    return np.array([[j in s for s in family] for j in range(N)],dtype=float)


def prefixes(order):
    return np.array([[int(j in order[:k]) for j in range(N)] for k in range(1,N+1)])


def test_orders():
    families = []
    records = []
    for rank in range(N+1):
        sets = list(map(frozenset,it.combinations(range(N),rank)))
        for length in range(1,len(sets)+1):
            for family in it.combinations(sets,length):
                incidence = indicators(family)
                witness = None
                for order in ORDERS:
                    counts = prefixes(order) @ incidence
                    prefix_max = counts.max(axis=1,keepdims=True)
                    compatible = np.all(counts==prefix_max,axis=0).any()
                    if not compatible and witness is None:
                        witness = list(order)
                yes = exchange(family)
                assert yes == (witness is None)
                if yes:
                    families.append(family)
                else:
                    # Known single-hit backgrounds fix the strict order of the loads.
                    # To minimize the heavy prefixes is to maximize their complements.
                    b = np.zeros(N)
                    b[witness] = 2*np.arange(N)
                    heavy = prefixes(witness[::-1])
                    scores = heavy @ incidence
                    floor = scores.min(axis=1)+heavy@b
                    lp = linprog(np.zeros(length),A_ub=scores,b_ub=floor-heavy@b,
                                 A_eq=np.ones((1,length)),b_eq=[1.],method='highs')
                    assert lp.status==2
                records.append(dict(family=[sorted(s) for s in family],exchange=yes,witness=witness,
                                    obstruction=None if yes else obstruction(family,N)))
    return families,records


def affine_tail(A, b, sums, mass, k):
    """Minimize the largest k-sum of affine scores; the simplex constraints are public."""
    subsets = list(it.combinations(range(N),k))
    selection = indicators(list(map(frozenset,subsets))).T
    left = np.column_stack([selection@A,-np.ones(len(subsets))])
    eq = np.column_stack([sums,np.zeros(len(mass))])
    lp = linprog(np.r_[np.zeros(A.shape[1]),1.],A_ub=left,b_ub=-selection@b,
                 A_eq=eq,b_eq=mass,bounds=[(0,None)]*A.shape[1]+[(None,None)],method='highs')
    assert lp.success
    return lp.fun,selection


def solve_springs(weights, patterns, eta, series):
    # Each positive weight is a compliance in series, a stiffness in parallel.
    result = []
    for j in range(N):
        ratios = np.where([j in s for s in patterns],eta,1.)
        if series:
            stiff = ratios / weights
            incidence = np.eye(len(weights))-np.eye(len(weights),k=-1)
            K = incidence.T @ (stiff[:,None]*incidence)
            force = np.eye(len(weights))[-1]
            result.append(float(force @ np.linalg.solve(K,force)))
        else:
            result.append(float(np.linalg.solve([[weights@ratios]],[1.])[0]))
    return np.array(result)


def mixed_checks(families):
    rng = np.random.default_rng(392743)
    eligible = [f for f in families if len(f)>1]
    worst_gap = 0.
    series_gap = 0.
    records = []
    for i in range(24):
        pair = [eligible[j] for j in rng.choice(len(eligible),2,replace=False)]
        mass = rng.dirichlet([1.,1.])
        b = rng.uniform(.05,.6,size=N)
        denom = 1+b.sum()
        A = indicators(pair[0]+pair[1])/denom
        sums = np.zeros((2,A.shape[1]))
        sums[0,:len(pair[0])] = 1.
        sums[1,len(pair[0]):] = 1.
        rows,limits = [],[]
        for k in range(1,N+1):
            best,S = affine_tail(A,b/denom,sums,mass,k)
            rows.extend(S@A)
            limits.extend(best-S@(b/denom))
        lp = linprog(np.zeros(A.shape[1]),A_ub=rows,b_ub=limits,A_eq=sums,b_eq=mass,method='highs')
        assert lp.success
        x = A@lp.x+b/denom
        for eta in (.2,.55,.85):
            beta = 1-eta
            h = 1/(1-beta*x)
            grad = beta*h*h
            physical = solve_springs(np.r_[lp.x,b]/denom,pair[0]+pair[1]+tuple({j} for j in range(N)),eta,False)
            np.testing.assert_allclose(physical,h,atol=1e-12,rtol=0)
            upper = np.full(N,-np.inf)
            for patterns in it.product(*pair):
                scores = solve_springs(np.r_[mass,b]/denom,patterns+tuple({j} for j in range(N)),eta,True)
                upper = np.maximum(upper,np.sort(scores)[::-1].cumsum())
            for k in range(1,N+1):
                tangent,S = affine_tail(grad[:,None]*A,h+grad*(b/denom-x),sums,mass,k)
                worst_gap = max(worst_gap,abs((np.sort(h)[-k:].sum()-tangent)/k))
                ranks = (S@(A*denom))
                gains = S@b + mass[0]*ranks[:,:len(pair[0])].max(axis=1)+mass[1]*ranks[:,len(pair[0]):].max(axis=1)
                formula = k + (1/eta-1)*gains.max()/denom
                series_gap = max(series_gap,abs((formula-upper[k-1])/k))
        records.append(dict(families=[[sorted(s) for s in f] for f in pair],mass=mass.tolist(),
                            background=b.tolist(),least_load=x.tolist()))
    assert max(worst_gap,series_gap)<1e-9
    return records, worst_gap, series_gap


def main():
    eligible,all_cases = test_orders()
    mixed,lower_gap,upper_gap = mixed_checks(eligible)
    # Parent groups have mass 1/2, 1/4, 1/4. The moving group splits into t and 1/2-t.
    patterns = ({0,1},{2,3},{0,2},{0,3})
    observations = []
    for t in (1/8,3/16):
        scores = solve_springs(np.array([t,.5-t,.25,.25]),patterns,.5,False)
        observations.append(np.sort(scores)[::-1].tolist())
    assert observations[1][0]>observations[0][0]
    np.testing.assert_allclose([np.mean(row[:3]) for row in observations],[16/11,2080/1449],rtol=0,atol=1e-14)
    sliding = obstruction(tuple(frozenset([i,i+1]) for i in range(3)),33,background_floor=0)
    assert sorted(map(len,sliding['tails'])) == [1,3]
    out = dict(sliding_obstruction=sliding,families=all_cases,positive=len(eligible),orders=len(ORDERS),records=mixed,
               transformed_checks=len(mixed)*3*N,lower_gap=lower_gap,upper_gap=upper_gap,counterexample=observations)
    (HERE/'exchange.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print(len(all_cases),'families;',len(eligible),'exchange families;',len(ORDERS),'orders;',out['transformed_checks'],'tails;',lower_gap,upper_gap)


if __name__=='__main__':
    main()
