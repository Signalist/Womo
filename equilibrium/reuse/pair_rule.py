"""Certify an affine pressure policy from an unrevealed single-exchange record."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, pairwise
from math import isqrt

BETA = F(1, 2)
SCALE = 10**16


def mix(u, v, t):
    return u + (v-u)*t


def pressure(h):
    return 1/(1-BETA*h)


@dataclass(frozen=True)
class Record:
    left: tuple
    right: tuple
    capacity: F

    def __post_init__(self):
        if self.capacity < 0 or len(self.left) != len(self.right) or len(self.left) < 2:
            raise ValueError('A record needs two exchange hits and a nonnegative capacity.')
        for t in (0, 1):
            for x in (0, self.capacity):
                hits = self.hits(t, x)
                if min(hits) < 0 or max(hits) > 1 or BETA*max(hits) >= 1:
                    raise ValueError('Feasible endpoint hits must have finite physical pressures.')

    def base(self, t):
        return [mix(a,b,t) for a,b in zip(self.left,self.right,strict=True)]

    def balance(self, t):
        a,b,*_ = self.base(t)
        return min(self.capacity, max(F(0),(b-a)/2))

    def hits(self, t, x):
        a,b,*other = self.base(t)
        return [a+x,b-x,*other]

    def vertices(self):
        nodes = {F(0), F(1)}
        def crossing(t,u,l,r):
            if l*r<0:
                nodes.add(mix(t,u,l/(l-r)))
        for level in [0,self.capacity]:
            centers = [(v[1]-v[0])/2-level for v in (self.left,self.right)]
            crossing(F(0),F(1),*centers)
        for t,u in pairwise(sorted(nodes)):
            left,right = [self.hits(v,self.balance(v)) for v in (t,u)]
            for i,j in combinations(range(len(left)),2):
                crossing(t,u,left[i]-left[j],right[i]-right[j])
        return sorted(nodes)


def mesh(rec, tails, factor):
    knots=rec.vertices()
    ts=[mix(a,b,F(i,factor)) for a,b in pairwise(knots) for i in range(factor)]+[F(1)]
    hits=[rec.hits(t,rec.balance(t)) for t in ts]
    pads={k:F(0) for k in tails}
    for l,r in pairwise(hits):
        order=sorted(range(len(l)),key=lambda i:l[i]+r[i],reverse=True)
        for k in tails:
            pad=sum(BETA**2*(r[i]-l[i])**2/(4*k*(1-BETA*max(r[i],l[i]))**3)
                    for i in order[:k])
            pads[k]=max(pads[k],pad)
    return ts,pads


def tube(rec,t,k,tol,inward):
    """Invert all top-k subsets at t. Square-root rounding contains the exact tube."""
    a,b,*other=rec.base(t)
    optimal=sorted(map(pressure,rec.hits(t,rec.balance(t))),reverse=True)
    cap=sum(optimal[:k])+k*tol
    fixed=sorted(map(pressure,other),reverse=True)
    if tol<0:
        return None
    center=(b-a)/2
    mid=(a+b)/2
    radii=[]
    if k-1<=len(fixed):
        allowed=cap-sum(fixed[:k-1])
        assert allowed>0
        radii.append((1-1/allowed)/BETA-mid)
    if k>=2:
        allowed=cap-sum(fixed[:k-2])
        d=1-BETA*mid
        square=(d*d-2*d/allowed)/BETA**2
        assert square>=0
        # A perfect square must not be expanded on an outward rounding.
        n=isqrt(square.numerator*SCALE**2//square.denominator)
        if not inward and n*n*square.denominator != square.numerator*SCALE**2:
            n+=1
        radii.append(F(n,SCALE))
    radius=min(radii)
    return max(F(0),center-radius),min(rec.capacity,center+radius)


def slopes(ts, intervals):
    if any(v is None or v[0]>v[1] for v in intervals):
        return None
    slope_l=slope_u=None
    for i,j in combinations(range(len(ts)),2):
        dt=ts[j]-ts[i]
        low=(intervals[j][0]-intervals[i][1])/dt
        high=(intervals[j][1]-intervals[i][0])/dt
        slope_l=low if slope_l is None else max(slope_l,low)
        slope_u=high if slope_u is None else min(slope_u,high)
        if slope_l>slope_u:
            return None
    return slope_l,slope_u


def line(ts, intervals):
    bounds=slopes(ts,intervals)
    if bounds is None:
        return None
    slope=sum(bounds)/2
    intercept=max(v[0]-slope*t for t,v in zip(ts,intervals,strict=True))
    assert all(l<=intercept+slope*t<=u for t,(l,u) in zip(ts,intervals,strict=True))
    return [intercept+slope*ts[0],intercept+slope*ts[-1]]


def bands(rec,ts,tails,levels,inward):
    result=[]
    for t in ts:
        b=[tube(rec,t,k,levels[k],inward) for k in tails]
        result.append(None if None in b else (max(v[0] for v in b),min(v[1] for v in b)))
    return result


def certify(rec,tails,tol,pieces=1):
    for f in (1,2,4,8):
        ts,pad=mesh(rec,tails,f)
        outer=bands(rec,ts,tails,{k:tol for k in tails},False)
        if pieces==1 and line(ts,outer) is None:
            return dict(status='fail',factor=f)
        inner=bands(rec,ts,tails,{k:tol-pad[k] for k in tails},True)
        rule=line(ts,inner)
        if rule is not None:
            return dict(status='pass',factor=f,knots=[F(0),F(1)],values=rule)
        if pieces==2:
            for h in rec.vertices()[1:-1]:
                j=ts.index(h)
                z=rec.balance(h)
                if inner[j] is None or not inner[j][0]<=z<=inner[j][1]:
                    continue
                pinned=inner.copy()
                pinned[j]=(z,z)
                l=line(ts[:j+1],pinned[:j+1])
                r=line(ts[j:],pinned[j:])
                if l is not None and r is not None:
                    return dict(status='pass',factor=f,knots=[F(0),h,F(1)],values=[l[0],z,r[-1]])
    return dict(status='unresolved',factor=8)


def canonical():
    r=F(1,140)
    return Record((F(0),3*r,r/2),(2*r,r,5*r/2),r)


if __name__=='__main__':
    tolerance=F(6522,10**7)
    for rec in [canonical(),Record((F(0),F(1,100),F(1,4)),(F(0),F(1,100),F(1,4)),F(1,100))]:
        for ks,p in [([1],1),([2],1),([1,2],1),([1,2],2)]:
            print(ks,p,certify(rec,ks,tolerance,p))
