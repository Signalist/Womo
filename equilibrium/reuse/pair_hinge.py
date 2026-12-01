"""Find or exclude a common two-piece pressure rule with an unrestricted hinge."""
from fractions import Fraction as F
from itertools import pairwise

from pair_rule import bands, line, mesh, mix, pressure, slopes, BETA


def reach(ts, intervals, split, rightward):
    """Envelope of all feasible lines outside the observed knot range."""
    if len(ts)==1:
        return [],[]
    bounds=slopes(ts,intervals)
    if bounds is None:
        return None
    lower,upper=bounds if rightward else bounds[::-1]
    low_offset=max(b[0]-lower*t for t,b in zip(ts,intervals,strict=True))
    high_offset=min(b[1]-upper*t for t,b in zip(ts,intervals,strict=True))
    return [tuple(low_offset+lower*t for t in split)],[tuple(high_offset+upper*t for t in split)]


def crossing(lows,highs):
    left,right=F(0),F(1)
    for a,b in lows:
        for c,d in highs:
            start,end=a-c,b-d
            if min(start,end)>0:
                return None
            if start>0:
                left=max(left,start/(start-end))
            if end>0:
                right=min(right,start/(start-end))
    return (left+right)/2 if left<=right else None


def join(ts, intervals, capacity, inner):
    if any(v is None or v[0]>v[1] for v in intervals):
        return None
    straight=line(ts,intervals)
    if straight is not None:
        return [F(0),F(1)],straight
    for j,(a,b) in enumerate(pairwise(ts)):
        split=(a,b)
        l=reach(ts[:j+1],intervals[:j+1],split,True)
        r=reach(ts[j+1:],intervals[j+1:],split,False)
        if l is None or r is None:
            continue
        lows=[(F(0),F(0)),*l[0],*r[0]]
        highs=[(capacity,capacity),*l[1],*r[1]]
        if inner:
            lows.append((intervals[j][0],intervals[j+1][0]))
            highs.append((intervals[j][1],intervals[j+1][1]))
        v=crossing(lows,highs)
        if v is None:
            continue
        h=mix(a,b,v)
        if h in (0,1):
            continue  # A hinge at a domain endpoint gives the excluded straight line.
        low=max(mix(c,d,v) for c,d in lows)
        high=min(mix(c,d,v) for c,d in highs)
        assert low<=high
        z=(low+high)/2
        lt=[t for t in ts if t<h]
        rt=[t for t in ts if t>h]
        left=line(lt+[h],intervals[:len(lt)]+[(z,z)])
        right=line([h]+rt,[(z,z)]+intervals[-len(rt):])
        assert left is not None and right is not None
        return [F(0),h,F(1)],[left[0],z,right[-1]]
    return None


def certify_free(rec,tails,tol):
    for factor in (1,2,4,8):
        ts,pad=mesh(rec,tails,factor)
        outer=bands(rec,ts,tails,{k:tol for k in tails},False)
        if join(ts,outer,rec.capacity,False) is None:
            return dict(status='fail',factor=factor)
        inner=bands(rec,ts,tails,{k:tol-pad[k] for k in tails},True)
        policy=join(ts,inner,rec.capacity,True)
        if policy is not None:
            knots,values=policy
            return dict(status='pass',factor=factor,knots=knots,values=values)
    return dict(status='unresolved',factor=8)


def verify_policy(rec,tails,rule,tol):
    """Reprice the policy and bound the oracle's curvature on each interval."""
    knots,values=rule['knots'],rule['values']
    base=rec.vertices()
    ts=sorted(set(knots)|{mix(a,b,F(i,rule['factor'])) for a,b in pairwise(base)
                          for i in range(rule['factor'])}|{F(1)})
    def data(t):
        i=next(i for i in range(len(knots)-1) if t<=knots[i+1])
        x=mix(values[i],values[i+1],(t-knots[i])/(knots[i+1]-knots[i]))
        assert 0<=x<=rec.capacity
        actual=sorted(map(pressure,rec.hits(t,x)),reverse=True)
        ideal=rec.hits(t,rec.balance(t))
        best=sorted(map(pressure,ideal),reverse=True)
        return ideal,{k:sum(actual[:k])/k-sum(best[:k])/k for k in tails}
    points=[data(t) for t in ts]
    worst=F(0)
    for (l,g),(r,h) in pairwise(points):
        order=sorted(range(len(l)),key=lambda i:l[i]+r[i],reverse=True)
        for k in tails:
            curve=sum(BETA**2*(l[i]-r[i])**2/(4*k*(1-BETA*max(l[i],r[i]))**3) for i in order[:k])
            worst=max(worst,max(g[k],h[k])+curve)
    assert worst <= tol
    return worst
