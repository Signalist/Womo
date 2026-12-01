"""Check high-cap pressure certification with an approximate regional total."""
import csv
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from random import Random

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from regional_feed_resistance import FOOTPRINTS

Q, R, H = F(3,5), F(2,5), F(2,3)
ALL = tuple(range(5))
NAMES = 'abcxy'


def interval_box(report, radius, selected=ALL):
    return tuple((max(0, value-radius),min(1,value+radius)) if i in selected else (0,1)
                 for i,value in enumerate(report))


def hit_interval(box, q_bounds):
    """Sharp range of c+x; None flags an incompatible report."""
    lo, hi = zip(*box, strict=True)
    if any(a>b for a,b in box):
        return None
    q_lo, q_hi = q_bounds
    s_lo, s_hi = lo[0]+lo[1], hi[0]+hi[1]
    lc, lx, ly = lo[2:]
    uc, ux, uy = hi[2:]
    possible_lo = max(q_lo,s_lo+lc,1-ux-uy)
    possible_hi = min(q_hi,s_hi+uc,1-lx-ly)
    if possible_lo > possible_hi:
        return None
    lower = max(lc+lx,1-s_hi-uy,q_lo-s_hi+lx,lc+1-q_hi-uy)
    upper = min(uc+ux,1-s_lo-ly,q_hi-s_lo+ux,uc+1-q_lo-ly)
    assert lower <= upper
    return lower,upper


def decision(box, q_bounds):
    interval = hit_interval(box,q_bounds)
    if interval is None:
        return 'inconsistent'
    if interval[1] <= H:
        return 'accept'
    return 'reject' if interval[0] > H else 'ambiguous'


def independent_check(box, q_bounds):
    expected = decision(box,q_bounds)
    if any(lo>hi for lo,hi in box):
        assert expected == 'inconsistent'
        return
    region = (1,1,1,0,0)
    bounds = np.array(box, dtype=float)
    geometry = (region,tuple(-v for v in region))
    budget = (float(q_bounds[1]),-float(q_bounds[0]))
    footprints = np.array(FOOTPRINTS, dtype=float)

    def solve(cost, cap=None):
        ineq = geometry if cap is None else np.vstack((geometry,footprints))
        rhs = budget if cap is None else np.r_[budget,np.full(len(footprints), float(cap))]
        ans = linprog(cost,A_ub=ineq,b_ub=rhs,A_eq=[(1,)*5],b_eq=[1],bounds=bounds)
        assert ans.status in (0,2), ans.message
        return ans

    if not solve(np.zeros(5)).success:
        assert expected == 'inconsistent'
        return
    target = np.array([0,0,1,1,0])
    sharp = hit_interval(box,q_bounds)
    assert all(abs(float(estimate)-direct)<1e-8 for estimate,direct in zip(
        sharp,(solve(target).fun,-solve(-target).fun),strict=True))
    if not solve(np.zeros(5),cap=H).success:
        assert expected == 'reject'
    else:
        extreme = max(-solve(-mask).fun for mask in footprints)
        assert expected == ('accept' if extreme <= float(H)+1e-8 else 'ambiguous')


def shares(a,b,c,x,y):
    result = a,b,c,x,y
    assert sum(result) == 1 and min(result) >= 0
    return result


def fixed_set_examples(d, eta):
    e = 2*d
    t = min(eta,e/2)
    s = t/8
    peak = H-e-t/2
    x, c = R-s, peak-(R-s)
    a = Q-c-s
    yield 0, shares(a,s,c,x,s), shares(a-e-t,s,c+e,x+t,s)
    yield 1, shares(s,a,c,x,s), shares(s,a-e-t,c+e,x+t,s)
    c = Q-2*s
    x = peak-c
    yield 4, shares(s,s,c,x,R-x), shares(s,s,c+t,x+e,R-x-e-t)
    c = F(2,5)
    a = b = (Q-c)/2
    x = H-2*e-t/2-c
    y = R-x
    change = (e+t)/2
    true = shares(a,b,c,x,y)
    yield 2, true, shares(a-change,b-change,c+e+t,x+e,y-e)
    yield 3, true, shares(a-change,b-change,c+e,x+e+t,y-e)


def check_fixed_set(d, eta):
    q_bounds = Q-eta,Q+eta
    rows = []
    for omitted,true,alternate in fixed_set_examples(d,eta):
        assert sum(true[:3]) == Q and min(true)>0
        assert q_bounds[0] <= sum(alternate[:3]) <= q_bounds[1]
        assert true[2]+true[3] < H < alternate[2]+alternate[3]
        same = tuple(i for i,(a,b) in enumerate(zip(true,alternate,strict=True)) if abs(a-b)<=2*d)
        assert len(same)==4 and omitted not in same
        truth_interval = interval_box(true,2*d)
        assert decision(truth_interval,q_bounds) == 'accept'
        midpoint = tuple((a+b)/2 for a,b in zip(true,alternate,strict=True))
        shared_box = interval_box(midpoint,d,same)
        assert decision(shared_box,q_bounds) == 'ambiguous'
        independent_check(truth_interval,q_bounds)
        independent_check(shared_box,q_bounds)
        rows.append([d,eta,NAMES[omitted],*true,*alternate,hit_interval(truth_interval,q_bounds)[1]])
    return rows


def transcript_three():
    d, eta = F(1,100), F(1,100)
    bounds = Q-eta,Q+eta
    actual = tuple(map(F,('.18','.12','.30','.35','.05')))
    report = tuple(map(F,('.19','.13','.31','.36','.055')))
    assert sum(actual)==1 and sum(actual[:3])==Q and all(abs(a-b)<=d for a,b in zip(actual,report,strict=True))
    assert decision(interval_box(report,d),bounds)=='accept'
    assert decision(interval_box(report,d,(0,1,4)),bounds)=='accept'
    independent_check(interval_box(report,d),bounds)
    independent_check(interval_box(report,d,(0,1,4)),bounds)
    for pair in combinations(ALL,2):
        box = interval_box(report,d,pair)
        assert decision(box,bounds)=='ambiguous'
        independent_check(box,bounds)


def uniform_fallback(d, eta):
    length = 1-H+2*d
    z = length/Q
    first = 2*z-z*z
    c = min(1,(length+eta)/Q)**2
    x, y = min(1,(length+eta)/R), min(1,length/R)
    assert c < min(first,x,y)
    return first,first,c,x,y



def determinant(rows):
    (a,b,c), (d,e,f), (g,h,i) = rows
    return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)


def rational_volume(constraints):
    """Use independent planar intersections and exact tetrahedron volumes."""
    vertices = set()
    for active in combinations(constraints,3):
        matrix,rhs = zip(*active,strict=True)
        denom = determinant(matrix)
        if not denom:
            continue
        point = tuple(F(determinant(tuple(tuple(rhs[i] if j==axis else n for j,n in enumerate(row))
                                            for i,row in enumerate(matrix))),denom) for axis in range(3))
        if all(sum(a*b for a,b in zip(normal,point,strict=True))<=cap for normal,cap in constraints):
            vertices.add(point)
    ordered = sorted(vertices)
    if len(ordered)<4:
        return F(0)
    mean = [sum(coord)/len(ordered) for coord in zip(*ordered,strict=True)]
    surface = ConvexHull(np.array(ordered,dtype=float))
    volume = F(0)
    for triangle in surface.simplices:
        matrix = [[coord-mean[j] for j,coord in enumerate(ordered[k])] for k in triangle]
        volume += abs(determinant(matrix))/6
    return volume


def extra_accept_mass(d, eta):
    e, threshold = 2*d, 1-H
    width = min(eta,e)
    formula = width*(e*e+e*width-width*width)/(Q*Q*R)
    if eta == 0:
        return formula
    base = [((1,1,1),threshold+2*e), ((1,1,0),threshold+e+eta),
            ((0,0,1),threshold+e+eta), ((1,1,0),Q), ((0,0,1),R)]
    exact_check = F(0)
    for large in range(3):
        faces = base.copy()
        for j in range(3):
            small_bound = tuple(int(i==j) for i in range(3))
            faces.append((tuple(-v for v in small_bound),-threshold-e if large==j else 0))
            if j!=large:
                faces.append((small_bound,e))
        exact_check += rational_volume(faces)
    assert formula == 2*exact_check/(Q*Q*R)
    return formula


def randomized_checks():
    rng = Random(1029)
    checks = 0
    for eta,d in product((F(0),F(1,100)),(F(0),F(1,100))):
        q_bounds = Q-eta,Q+eta
        for i in range(48):
            used = rng.sample(ALL,rng.randint(1,5))
            actual_q = q_bounds[i%2] if i%3==0 else Q
            a = actual_q*rng.randrange(61)/60
            b = (actual_q-a)*rng.randrange(61)/60
            x = (1-actual_q)*rng.randrange(61)/60
            true = shares(a,b,actual_q-a-b,x,1-actual_q-x)
            report = tuple(max(0,min(1,t+F(rng.randrange(-2,3),2)*d)) for t in true)
            if i%4==0:
                report = tuple(F(rng.randrange(101),100) for _ in used)
                by_branch = dict(zip(used,report,strict=True))
                report = tuple(by_branch.get(j,F(0)) for j in ALL)
            box = interval_box(report,d,used)
            independent_check(box,q_bounds)
            checks += 1
            if eta==0 and i%4!=0 and d:
                full = decision(interval_box(true,2*d),q_bounds)
                pair = decision(interval_box(true,2*d,(2,3)),q_bounds)
                assert full == pair
    return checks


def main():
    radii = tuple(map(F,('0.0001','0.001','0.01')))
    rows = [row for d,eta in product(radii,repeat=2) for row in check_fixed_set(d,eta)]
    transcript_three()
    count = randomized_checks()
    with Path(__file__).with_name('regional-total-error.csv').open('w',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('branch_error','group_error','omitted',*(f'true_{n}' for n in NAMES),
                         *(f'alt_{n}' for n in NAMES),'full_worst_hit_upper'))
        writer.writerows(rows)
    typical_gain = extra_accept_mass(F(1,100),F(1,100))
    assert typical_gain == F(1,28800)
    assert extra_accept_mass(F(1,100),F(0)) == 0
    assert extra_accept_mass(F(1,100),F(1,50)) == extra_accept_mass(F(1,100),F(1,30))
    print('Extra worst-report acceptances from measuring all five rather than c,x:', typical_gain)
    fallback = uniform_fallback(F(1,100),F(1,100))
    assert fallback[2:] == (F(11881,32400), F(109,120), F(53,60))
    print('Checked', len(rows), 'fixed-set exclusions and one sharp three-report certificate.')
    print('Verified', count, 'randomized independent original-footprint LP cases.')
    print('One-read fallback under 1% branch and group errors:', ', '.join(map(str,fallback)))


if __name__=='__main__':
    main()
