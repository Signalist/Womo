"""Check exact pressure decisions from partial noisy branch measurements."""

import csv
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
from random import Random

import numpy as np
from scipy.optimize import linprog

from regional_parallel_switch import COLUMNS, maximum_hit, nominal_state


HERE = Path(__file__).resolve().parent
ALL = frozenset(range(len(COLUMNS)))
NAMES = 'a b c x y'.split()
ZERO = F(0)


def intervals(q, reports, radius, selected=ALL):
    caps = (q,q,q,1-q,1-q)
    return tuple((max(ZERO,value-radius),min(cap,value+radius)) if i in selected else (ZERO,cap)
                 for i,(value,cap) in enumerate(zip(reports,caps,strict=True)))


def decision(q, h, box):
    """Return the verdict shared by every state compatible with the intervals."""
    r = 1-q
    lo,hi = zip(*box,strict=True)
    lower_x = max(lo[3],r-hi[4])
    upper_x = min(hi[3],r-lo[4])
    if (any(l>u for l,u in box) or not sum(lo[:3])<=q<=sum(hi[:3]) or lower_x>upper_x):
        return 'inconsistent'
    lower_a = max(lo[0],q-hi[1]-hi[2])
    lower_c = max(lo[2],q-hi[0]-hi[1])
    upper_c = min(hi[2],q-lo[0]-lo[1])
    peak = max(q-lower_a,q-lower_c,upper_c+upper_x,r-lower_x)
    if peak<=h:
        return 'accept'
    need_x = max(lower_x,r-h)
    need_a = max(lo[0],q-h)
    need_c = max(lo[2],q-h)
    cap_c = min(hi[2],h-need_x)
    if (need_x>upper_x or need_a>hi[0] or need_c>cap_c
            or need_a+lo[1]+need_c>q or hi[0]+hi[1]+cap_c<q):
        return 'reject'
    return 'ambiguous'


def direct_check(q,h,box):
    """Independently solve the feasibility and pressure extrema on the original masks."""
    eq = ((1,1,1,0,0),(0,0,0,1,1))
    masses = (float(q),float(1-q))
    masks = np.array([[int(j in (i,i+1)) for i in COLUMNS] for j in range(max(COLUMNS)+2)])
    bounds = [(float(l),float(u)) for l,u in box]
    zero = np.zeros(len(COLUMNS))
    if any(l>u for l,u in box):
        return 'inconsistent'

    def solve(c, cap=None):
        native = {} if cap is None else dict(A_ub=masks,b_ub=np.repeat(float(cap),len(masks)))
        result = linprog(c,A_eq=eq,b_eq=masses,bounds=bounds,method='highs',**native)
        assert result.status in (0,2), result.message
        return result

    if not solve(zero).success:
        return 'inconsistent'
    if not solve(zero,cap=h).success:
        return 'reject'
    peak = max(-solve(-foot).fun for foot in masks)
    return 'accept' if peak<=float(h)+1e-8 else 'ambiguous'


def from_witnesses():
    q,d,h = F('0.60'),F('0.01'),F('0.35')
    rows = []
    pairs = (
        ({0},('.22','.27','.06'),('.251','.255','.06')),
        ({1},('.235','.235','.07'),('.251','.251','.07')),
        ({2},('.27','.22','.06'),('.255','.251','.06')),
        ({3,4},('.251','.251','.02'),('.251','.251','.06')),
    )
    exclusions = []
    for removed,before,after in pairs:
        true = nominal_state(q,*map(F,before))
        other = nominal_state(q,*map(F,after))
        assert maximum_hit(true)>h>=maximum_hit(other)
        overlap = {i for i in ALL if abs(true[i]-other[i])<=2*d}
        assert overlap==ALL-removed
        assert decision(q,h,intervals(q,true,2*d))=='reject'
        assert decision(q,h,intervals(q,true,2*d,overlap))=='ambiguous'
        exclusions.append((true,overlap))
        rows.append((f'worst-error reject, omit {"".join(NAMES[i] for i in sorted(removed))}',
                     h, true, other, 'reject', 'ambiguous'))

    # Every fixed three-read set misses a part of one of these four witnesses.
    for order in combinations(ALL,3):
        assert any(set(order)<=overlap and decision(q,h,intervals(q,t,2*d,order))=='ambiguous'
                   for t,overlap in exclusions)

    h = F('0.342')
    report = tuple(map(F,('.26','.06','.26','.06','.33')))
    actual = nominal_state(q,*map(F,('.265','.265','.065')))
    assert maximum_hit(actual)<=h
    assert all(abs(a-b)<=d for a,b in zip(actual,report,strict=True))
    assert decision(q,h,intervals(q,report,d))=='accept'
    for i, values in enumerate((('.28','.25','.065'),('.25','.26','.065'),
                                ('.25','.28','.065'),('.26','.27','.075'),('.265','.265','.055'))):
        other = nominal_state(q,*map(F,values))
        assert maximum_hit(other)>h
        assert all(abs(other[j]-report[j])<=d for j in ALL-{i})
        assert decision(q,h,intervals(q,report,d,ALL-{i}))=='ambiguous'
        rows.append((f'conditional accept, omit {NAMES[i]}',h,report,other,'accept','ambiguous'))

    # All reports can certify a particular high-cap case that the pair leaves open.
    h = F(2,3)
    high_report = tuple(map(F,('.14','.14','.34','.31','.09')))
    high_true = nominal_state(q,*map(F,('.135','.33','.31')))
    assert all(abs(a-b)<=d for a,b in zip(high_report,high_true,strict=True))
    assert decision(q,h,intervals(q,high_report,d))=='accept'
    assert decision(q,h,intervals(q,high_report,d,{2,3}))=='ambiguous'
    high_other = nominal_state(q,*map(F,('.12','.35','.32')))
    assert maximum_hit(high_other)>h
    assert all(abs(high_other[j]-high_report[j])<=d for j in (2,3))
    rows.append(('conditional accept, only cx',h,high_report,high_other,'accept','ambiguous'))
    return rows


def check_rule():
    rng = Random(20261201)
    n = 0
    for q in (F('0.55'),F('0.60'),F('0.65')):
        for h in (F(1,3),F('0.342'),F('0.45'),q,F(2,3),F('0.99')):
            for d in (F('0.01'),F('0.04')):
                for trial in range(6):
                    radius = d if trial<3 else 2*d
                    split_a,split_c = sorted([rng.randrange(41),rng.randrange(41)])
                    truth = nominal_state(q,q*split_a/40,q*(split_c-split_a)/40,(1-q)*rng.randrange(41)/40)
                    report = tuple(max(ZERO,min(cap,v+(rng.choice((-1,0,1))*d if trial<3 else 0)))
                                   for v,cap in zip(truth,(q,q,q,1-q,1-q),strict=True))
                    selected = ALL if not trial%3 else rng.sample(sorted(ALL),rng.randrange(1,5))
                    box = intervals(q,report,radius,selected)
                    expected = decision(q,h,box)
                    assert expected==direct_check(q,h,box)
                    n += 1
                    if trial>=3:
                        assert decision(q,h,intervals(q,truth,radius))==decision(q,h,intervals(q,truth,radius,ALL-{4}))
    for q,report in ((F('0.60'),(F('0.28'),)*5),(F('0.55'),(ZERO,)*5)):
        box = intervals(q,report,F('0.01'))
        assert decision(q,F('0.34'),box)==direct_check(q,F('0.34'),box)=='inconsistent'
        n += 1
    return n


def main():
    records = from_witnesses()
    n = check_rule()
    with (HERE/'branch-interval-witnesses.csv').open('w') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['check','hit_cap','truth_or_report','compatible_opposite_state','full_verdict','partial_verdict'])
        for description,h,base,other,full,partial in records:
            writer.writerow([description,h,' '.join(map(str,base)),' '.join(map(str,other)),full,partial])
    print(f'{len(records)} exact witnesses and {n} independent LP comparisons checked.')


if __name__=='__main__':
    main()
