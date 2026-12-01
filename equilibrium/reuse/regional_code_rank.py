"""Certify pressure report error directly from regional masses and the hit geometry."""
import csv
from fractions import Fraction as F
from functools import lru_cache
from math import ceil, floor
from time import process_time

from local import COLS, Q
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, UNIT
from read_one import LIMIT, MENU
from regional_code_transfer import arms, cohort, sensitivity, simple_bound
from regional_read_codes import GRID
from regional_rocks import fields

S = 10**10
M = 33


def field_bounds(row, raw, location):
    queried, read = location
    left_low, left_high, right_low, right_high, masses = [],[],[],[],[]
    positive, negative = [], []
    encodings = [v if v is not None else (
        [F(q,Q) for q in row['mass']],[F(b,Q) for b in row['background']]) for v in raw.values()]
    for j in range(M):
        choices = [[c in (j-1,j) for c in cols] for cols in COLS]
        selected = read in (j-1,j)
        residual = [v for c,v in zip(COLS[queried],choices[queried],strict=True) if c!=read]
        positive.append(selected and not all(residual))
        negative.append(not selected and any(residual))
        left_lo,left_hi,right_lo,right_hi = [],[],[],[]
        for q,b in encodings:
            common_lo = b[j]+sum(q[g]*all(c) for g,c in enumerate(choices) if g!=queried)
            common_hi = b[j]+sum(q[g]*any(c) for g,c in enumerate(choices) if g!=queried)
            left_lo.append(floor(S*(common_lo+q[queried]*all(residual))))
            left_hi.append(ceil(S*(common_hi+q[queried]*any(residual))))
            right_lo.append(floor(S*(common_lo+q[queried]*selected)))
            right_hi.append(ceil(S*(common_hi+q[queried]*selected)))
            masses.append(ceil(S*q[queried]))
        left_low.append(min(left_lo))
        left_high.append(max(left_hi))
        right_low.append(min(right_lo))
        right_high.append(max(right_hi))
    return left_low,left_high,right_low,right_high,positive,negative,max(masses)


def sums_k(nums, k):
    return sum(sorted(nums,reverse=True)[:k])


def ceil_div(n,d):
    return -(-n//d)


def aff(left,right,t,upper):
    n,d = t.numerator,t.denominator
    value = left*(d-n)+right*n
    return ceil_div(value,d) if upper else value//d


def regional_bound(row,raw,location):
    lo0,hi0,lo1,hi1,pos,neg,m = field_bounds(row,raw,location)

    @lru_cache(maxsize=None)
    def endpoints(a):
        return ([aff(v,w,a,False) for v,w in zip(lo0,lo1,strict=True)],
                [aff(v,w,a,True) for v,w in zip(hi0,hi1,strict=True)])

    def bound(a,b,retention):
        la,ha = endpoints(a)
        lb,hb = endpoints(b)
        low = [min(v,w) for v,w in zip(la,lb,strict=True)]
        high = [min(S,max(v,w)) for v,w in zip(ha,hb,strict=True)]
        lower_sorted = sorted(low,reverse=True)
        slope = [ceil_div(2*UNIT*m*S,(2*S-h)**2) for h in high]
        pressure = [ceil_div(2*UNIT*S,2*S-h) for h in high]
        widths = []
        for k in (1,2):
            eligible = [h>=lower_sorted[k-1] for h in high]
            move = max(sums_k([d for d,e,direction in zip(slope,eligible,can,strict=True)
                               if e and direction],k) for can in (pos,neg))
            scale = sums_k(pressure,k)
            widths.append(ceil(((b-a)*move+(1-retention)*scale)/k))
        return max(widths)
    return bound


def longest(bound,retention):
    cuts = [0]
    while cuts[-1]<GRID:
        a = F(cuts[-1],GRID)
        l,r = cuts[-1]+1,GRID+1
        if bound(a,F(l,GRID),retention)>LIMIT:
            return []
        while r-l>1:
            m = (l+r)//2
            if bound(a,F(m,GRID),retention)<=LIMIT:
                l = m
            else:
                r = m
        cuts.append(l)
    return cuts


def uniform_count(row,raw,loc,retention):
    required = []
    for slope,peak in sensitivity(row,raw,loc):
        margin = F(LIMIT,UNIT)-(1-retention)*peak
        assert margin>0
        required.append(ceil(slope/margin))
    return max(1,max(required))


def main():
    start = process_time()
    engines = {'head':Independent(N),'flow':Plenum()}
    alternatives = list(arms())
    rows = []
    for identity,material in cohort():
        site,source,idx,_,_,sha = identity
        row,raw = fields(engines,material)
        for rid,col in ((59,29),(61,31)):
            loc = MENU[rid]
            bound = regional_bound(row,raw,loc)
            for name,retention,cuts in alternatives:
                old = simple_bound(row,raw,loc,cuts,retention)
                ranked = max(bound(a,b,retention) for a,b in zip(cuts,cuts[1:]))
                arm = dict(site=site, source=source,index=idx,sha256=sha,column=col,
                           arm=name,old_bound=old,rank_bound=ranked,bins=len(cuts)-1,cuts='',
                           uniform_certified_bins='')
                rows.append(arm)
            for name,retention in [('new_exact',F(1)),('new_calibrated',F(9999,10001))]:
                cuts = longest(bound,retention)
                assert cuts
                ranked = max(bound(F(a,GRID),F(b,GRID),retention) for a,b in zip(cuts,cuts[1:]))
                assert ranked<=LIMIT
                n_uniform = uniform_count(row,raw,loc,retention)
                rows.append(dict(site=site,source=source,index=idx,sha256=sha,column=col,arm=name,
                                 old_bound='',rank_bound=ranked,bins=len(cuts)-1,
                                 cuts=' '.join(map(str,cuts)),uniform_certified_bins=n_uniform))
        print(site,source,idx,round(process_time()-start,2),flush=True)
    assert len(rows)==36*2*8 and process_time()-start<=120
    with (HERE/'regional-code-rank.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
