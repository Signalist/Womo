"""Exact excess-risk certificates for two locally ordered tail objectives."""
import itertools
import json
from fractions import Fraction as F
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'throughflow'))
from overlap_records import COLUMNS, Q

ZERO = (0, 0, 0)
HIGH = (1, 0, 0)
TWO = (0, 1, 1)
THIRD = (0, 0, 1)
PATTERNS = [tuple(sorted({tuple(int(j in (c,c+1)) for j in (1,2,3)) for c in cols}))
            for cols in COLUMNS]
HIGH_SET = {1}
MIDDLE_SET = {2,3}
OUTSIDE = set(range(33))-HIGH_SET-MIDDLE_SET


def counts(sets, heavy, middle):
    for e in sets:
        if e.isdisjoint(heavy):
            assert len(e&middle)>=2


def small_families():
    records=[]
    for r in range(5):
        all_sets=list(map(frozenset,itertools.combinations(range(4),r)))
        for size in range(1,len(all_sets)+1):
            for group in itertools.combinations(all_sets,size):
                found=[]
                for a,b in itertools.product(group,repeat=2):
                    for i in sorted(a-b):
                        fixed=a-{i}
                        heavy={j for j in set().union(*group)-fixed if fixed|{j} in group}
                        if heavy&b:
                            continue
                        middle=set().union(*group)-fixed-heavy
                        assert i in heavy and len(b&middle)>=2 and b.isdisjoint(heavy)
                        counts(group,heavy,middle)
                        d=1+6*len(heavy)+4*len(middle)
                        assert F(d-4,d-7)**2<=F(121,64)<2
                        found.append([sorted(a),sorted(b),i,sorted(heavy),sorted(middle)])
                records.append(dict(family=[sorted(x) for x in group],failures=found))
    return records


def background(mass):
    lo,hi=[],[]
    for j in range(33):
        lo.append(sum(q for q,cols in zip(mass,COLUMNS) if all(j in (c,c+1) for c in cols)))
        hi.append(sum(q for q,cols in zip(mass,COLUMNS) if any(j in (c,c+1) for c in cols)))
    mid=max(0,max(hi[j] for j in OUTSIDE)-min(lo[j] for j in MIDDLE_SET)+1)
    high=max(0,mid+max(hi[j] for j in MIDDLE_SET)-lo[1]+1)
    d=Q+high+2*mid
    fallback=F(d-mid-min(lo[j] for j in MIDDLE_SET),d-high-hi[1])**2>=2
    if fallback:
        mid,high=4*Q,6*Q
        d=Q+high+2*mid
    assert mid+min(lo[j] for j in MIDDLE_SET)>max(hi[j] for j in OUTSIDE)
    assert high+lo[1]>mid+max(hi[j] for j in MIDDLE_SET)
    ratio=F(d-mid-min(lo[j] for j in MIDDLE_SET),d-high-hi[1])**2
    assert ratio<2
    return mid, high, d, lo, hi, ratio, fallback


def frontier(mass):
    constant=[0]*3
    free=0
    for q,choices in zip(mass,PATTERNS):
        if ZERO in choices:
            chosen=ZERO
        elif HIGH in choices and TWO in choices:
            assert set(choices)=={HIGH,TWO,(1,1,0)}
            free+=q
            continue
        elif THIRD in choices:
            assert set(choices)<={THIRD,TWO,(1,1,0)}
            chosen=THIRD
        else:
            assert HIGH in choices and set(choices)<={HIGH,(1,1,0)}
            chosen=HIGH
        constant=[a+q*v for a,v in zip(constant,chosen)]
    return constant, free


def risks(x, beta, d):
    h=[1/(1-beta*v/d) for v in x]
    deriv=[beta*v*v/d for v in h]
    return (h[0],sum(h)/3), ([deriv[0],0,0],[v/3 for v in deriv])


def support_slack(x,gradient,mass,b):
    # Full regional catalogue; no one-dimensional frontier reduction enters.
    minimum=sum(q*min(sum(g*a for g,a in zip(gradient,choice)) for choice in choices)
                for q,choices in zip(mass,PATTERNS))
    return sum(g*(a-c) for g,a,c in zip(gradient,x,b))-minimum


def compromise(mass, eta):
    mid,high,d,lo,hi,ratio,fallback=background(mass)
    raw,free=frontier(mass)
    b=[high,mid,mid]
    beta=1-eta
    def evaluate(t):
        x=[high+raw[0]+t,mid+raw[1]+free-t,mid+raw[2]+free-t]
        values,grad=risks(x,beta,d)
        return x,values,grad
    left,r0,g0=evaluate(F(0))
    right,r1,g1=evaluate(F(free))
    best=[r0[0],r1[1]]
    assert support_slack(left,g0[0],mass,b)==support_slack(right,g1[1],mass,b)==0
    a,c=F(0),F(free)
    for _ in range(46):
        t=(a+c)/2
        _,v,_=evaluate(t)
        if v[0]-best[0]<v[1]-best[1]:
            a=t
        else:
            c=t
    t=(a+c)/2
    x,v,grad=evaluate(t)
    excess=[k-j for k,j in zip(v,best)]
    slope=[g[0]-g[1]-g[2] for g in grad]
    mixture=-slope[1]/(slope[0]-slope[1])
    assert 0<mixture<1
    weighted=[mixture*v1+(1-mixture)*v2 for v1,v2 in zip(*grad)]
    lower=mixture*excess[0]+(1-mixture)*excess[1]-support_slack(x,weighted,mass,b)
    upper=max(excess)
    def dh(a):
        return beta/(1-beta*F(a,d))**2
    ah=dh(high+lo[1])
    cm=2*dh(mid+min(lo[j] for j in MIDDLE_SET))-dh(high+hi[1])
    guaranteed=F(free,d)/(1/ah+3/cm)
    assert 0<guaranteed<=upper and 0<lower<=upper and upper-lower<F(1,10**13)
    return dict(eta=str(eta),minimum=list(map(str,best)),free=free,t=str(t),
                lower=str(lower),upper=str(upper),guaranteed=str(guaranteed))


def main():
    rows=json.loads((HERE.parent/'throughflow/overlap-records.json').read_text())['rows']
    small=small_families()
    results=[]
    for row in rows:
        mass=row['mass']
        mid,high,d,lo,hi,ratio,fallback=background(mass)
        risks_by_contrast=[compromise(mass,e) for e in [F(1,2),F(1,5),F(4,5)]]
        results.append(dict(core=row['core'],i=row['i'],middle=mid,high=high,total=d,
                            slope_ratio=str(ratio),fallback=fallback,contrasts=risks_by_contrast))
    out=dict(families=small,rows=results)
    (HERE/'conflict.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print(len(small),'families,',sum(bool(r['failures']) for r in small),'negative,',
          sum(len(r['failures']) for r in small),'ordered exchange failures;',len(results),'flow records.')


if __name__=='__main__':
    main()
