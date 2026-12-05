"""Audit sharp local and minimax bounds for binary inlet flows."""

import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path

from pair_budget import value
from pair_exact import loss
from saigup_inlet import ROOT
from saigup_layout_transfer import optimize_path, write_rows

CASES = ((2,2,2),(2,3,3),(3,2,3),(3,3,5),(4,4,8))
GUARD = F(7,4)


def delta(n):
    return F(comb(n-1,(n-1)//2), 2**(n-1))


def extremal_table(n):
    vertices = 2**n
    edges = [(x, x|1<<i) for i in range(n) for x in range(vertices) if not x & (1<<i)]
    sign = sum(1<<x for x in range(vertices) if x.bit_count()%2)
    allowed, peak = 0, 0
    for table in range(2**vertices):
        if any(((table>>i)&1) > ((table>>j)&1) for i,j in edges):
            continue
        allowed += 1
        peak = max(peak, abs((table & sign).bit_count() - (table & ~sign).bit_count()))
    assert F(peak,2**(n-1)) == delta(n)
    return n, allowed, str(delta(n))


def verify_threshold_formula():
    for n in range(2,65):
        first = sum((n-2*i)*comb(n,i) for i in range((n+1)//2))
        assert F(2*first,n*2**n) == delta(n)


class Terms:
    def __init__(self, b, budget, worlds, factor):
        self.b = b
        self.worlds = worlds
        self.length = 2*b*((budget+1)//2)
        self.ports = (self.length+1)*2*worlds-1
        self.factor = factor
        self.low, self.step = 1-F(1,4*b), F(1,2*b)
        self.norm = 2*worlds*self.length + (2*worlds-1)*GUARD
        self.denominator = 2**(2*b)
        base = factor*b*self.low/self.norm
        step = factor*self.step/self.norm
        self.cutoff = 2*loss(base)+(b+F(1,2))*step*base*(2+base)/(1+base)**2
        assert 2*loss(GUARD/self.norm) < self.cutoff
        assert loss(1-factor*budget*b*GUARD/self.norm) > self.cutoff
        assert loss(factor*b*(self.low+self.step)/self.norm) < self.cutoff
        assert not self.passes(b,b,1,0,0,0)
        crosses = self.histogram(b,b,0,0)
        assert F(abs(crosses[0]-crosses[1]), self.denominator//2) == delta(2*b)

    def guards(self,start,width):
        period = self.length+1
        return (start+width)//period - start//period

    def mass(self,width,guards,count):
        return self.factor*((width-guards)*self.low+guards*GUARD+count*self.step)/self.norm

    def passes(self,left,right,first,second,i,j):
        return (loss(self.mass(left,first,i)) + loss(self.mass(right,second,j))) <= self.cutoff

    @lru_cache(None)
    def histogram(self,left,right,first,second):
        counts = [0,0]
        for i,j in product(range(left-first+1),range(right-second+1)):
            if self.passes(left,right,first,second,i,j):
                counts[(i+j)%2] += comb(left-first,i)*comb(right-second,j)
        return counts

    @lru_cache(None)
    def inner(self,width,guards):
        if width < 2:
            return 0
        passed = sum(comb(width-guards,k) for k in range(width-guards+1)
                     if loss(self.mass(width,guards,k)) <= self.cutoff)
        return (width-1)*passed*2**(2*self.b-width+guards)

    def score(self,i,left,right,world):
        second = self.guards(i,right)
        internal = self.inner(right,second)*self.worlds
        if not left or not right:
            return internal
        first = self.guards(i-left,left)
        p = self.histogram(left,right,first,second)
        if left == right == self.b and not (first or second):
            owner = (i-left)//(2*(self.length+1))
            preferred = self.b%2
            if world == -1:
                return internal + 2*(p[preferred]+(self.worlds-1)*p[1-preferred])
            return internal + 2*self.worlds*p[preferred if owner == world else 1-preferred]
        return internal + self.worlds*sum(p)*2**(2*self.b-left-right+first+second)


class AsTerms:
    def __init__(self, score):
        self.score = score

    def __getitem__(self, key):
        return self.score(*key)


def verify(b,budget,worlds,factor):
    data = Terms(b,budget,worlds,factor)
    widths = tuple(range(1,b+1))
    scale = data.denominator*worlds
    p = delta(2*b)
    base = budget*(b-1)+F(budget-1,2)
    informed = base+(budget-1)*p
    pooled = base+(budget-1)*p/worlds
    trains = [tuple(tuple(range(i,i+b)) for i in range(start,start+b*budget,b))
              for start in range(0,data.ports,2*(data.length+1))]
    assert len(trains)==worlds
    for world in (*range(worlds), -1):
        reward = lru_cache(None)(lambda i,l,r: data.score(i,l,r,world))
        opt = max(optimize_path(data.ports,n,widths,reward)[0] for n in range(budget+1))
        expected = informed if world>=0 else pooled
        assert F(opt,scale) == expected
        published = [F(value(groups,AsTerms(reward)),scale) for groups in trains]
        assert sum(published)/worlds == pooled
        if world>=0:
            assert published[world]==informed and published.count(base)==worlds-1
    return b,budget,worlds,data.ports,str((factor-1)/(factor+1)),str(informed),str(informed-pooled)


def compositions(total, n):
    if n==1:
        yield (total,)
        return
    for x in range(total+1):
        for rest in compositions(total-x,n-1):
            yield (x,*rest)


def verify_slice(n,h):
    signed = Counter()
    for total,direction in ((h,1),(h+1,-1)):
        weight = F(direction,comb(total+n-1,n-1))
        for x in compositions(total,n):
            for mask in range(2**n):
                y = tuple(h+1 if mask&1<<i else x[i] for i in range(n))
                signed[y] += weight*(-1)**mask.bit_count()
    for i in range(n):
        marginal = Counter()
        for x,w in signed.items():
            marginal[x[:i]+x[i+1:]] += w
        assert all(w==0 for w in marginal.values())
    assert sum(w for x,w in signed.items() if sum(x)<=h)==1
    mass = sum(w for w in signed.values() if w>0)
    lower = 1/(1+F((2**n-1)*(n-1),h+n))
    assert 1/mass >= lower
    return n,h,h+2,len(signed),str(1/mass),str(lower)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT)
    out=p.parse_args().output
    verify_threshold_formula()
    write_rows(out/"binary-marginals-tables.csv", "ports monotone_tables sharp_contrast",
               [extremal_table(n) for n in (2,3,4)])
    write_rows(out/"binary-marginals-regret.csv", "width budget candidate_worlds ports error_rate informed_yield "
               "minimax_regret", [verify(b,B,k,t) for b,B,k in CASES for t in (F(1),F(401,399))])
    write_rows(out/"marginal-slice-audit.csv", "ports cutoff levels signed_support contrast guaranteed_contrast",
               [verify_slice(n,h) for n,h in product((2,4,6),(3,6,10))])
