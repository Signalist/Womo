"""Certify the last unresolved read by bounding the moving individual pressure optima."""
import argparse
from fractions import Fraction as F
from itertools import accumulate, product
from time import process_time

import numpy as np

from absolute import shares, tail_costs
from before_read import PROOF, PUBLIC, prefixes
from compromise_verify import POINT, Q, WEIGHT, ceil_div, weights
from continuum import ceil_units, concave_slopes
from local import M, support
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition, fresh, price
from read_one_precision import sharpen
from read_one_study import write

FILE = HERE/'before-read-39.json.gz'
LOW_BETA = F(9,10)
SCALE = 10**15


def pressure_plane(dual, k, center):
    z = weights(dual['z'],k)
    n, d = center.numerator, center.denominator*POINT
    slopes, constant = [],0
    for w,p in zip(z,dual['t'],strict=True):
        assert 0 <= p < POINT
        sq = (d-n*p)**2
        slopes.append(w*(SCALE*d*d//sq))
        constant -= w*ceil_div(SCALE*(n*p)**2,sq)
    return slopes, F(constant,k*WEIGHT*SCALE)


class Knot:
    def __init__(self,row,cert,loc,s,saved=None):
        self.sub = condition(row,loc,s)
        if saved is None:
            _,anchor = price(self.sub,cert,loc)
            base = fresh(self.sub,np.array(anchor,dtype=float))
            joints,physical = sharpen(self.sub,base)
            # Pick a single allocation for every strength on this reply.
            # Compare certified endpoint physical costs with the better
            # lower bound from the prefix profile and individual tangents.
            options = [joints[0]['joint']['x'],joints[1]['joint']['x'],base['joint']['x']]
            lower = tail_costs(concave_slopes(prefixes(self.sub,base['individual'])))
            for k,e in enumerate(physical,1):
                slope,c = pressure_plane(e,k,F(1))
                floor = c + F(support(self.sub['mass'],self.sub['background'],slope,self.sub['columns']),
                              k*WEIGHT*SCALE*Q)
                lower[k-1] = max(lower[k-1],floor)
            def score(x):
                return max(a-b for a,b in zip(tail_costs(shares(self.sub,x)),lower,strict=True))
            x = min(options,key=score)
            saved = dict(x=x,z=[r['z'] for r in base['individual']],
                         physical=[dict(z=r['z'],t=r['t']) for r in physical])
        self.saved = saved
        self.y = shares(self.sub,saved['x'])
        self.individual = [dict(z=z) for z in saved['z']]
        self.costs = {}
        self.planes = {}

    def cost(self,beta):
        if beta not in self.costs:
            self.costs[beta] = tail_costs([beta*t for t in self.y])
        return self.costs[beta]

    def lower(self,k,center,other):
        key = k,center,id(other)
        if key not in self.planes:
            slope,c = pressure_plane(self.saved['physical'][k-1],k,center)
            row = other.sub
            coeff = F(support(row['mass'],row['background'],slope,row['columns']),k*WEIGHT*SCALE*Q)
            self.planes[key] = c,coeff
        return self.planes[key]


def low_cap(nodes):
    # The prefix gap is monotone in strength, for each interpolated allocation.
    beta = LOW_BETA
    estimates = []
    for side,node in enumerate(nodes):
        lower = [prefixes(n.sub,node.individual) for n in nodes]
        v = concave_slopes(lower[side])
        excess = []
        for n,p in zip(nodes,lower,strict=True):
            inc = (a-b for a,b in zip(p,[F(0),*p[:-1]],strict=True))
            term = ((beta*w-(beta*t)**2)/(1-beta*t)**2 for w,t in zip(inc,v,strict=True))
            excess.append([cost-s/k for k,(cost,s) in enumerate(zip(n.cost(beta),accumulate(term),strict=True),1)])
        estimates.append(list(map(max,zip(*excess,strict=True))))
    return ceil_units(max(map(min,zip(*estimates,strict=True))))


def high_cap(nodes,lo,hi):
    corners = [(n,beta,n.cost(beta)) for n,beta in product(nodes,[lo,hi])]
    cap = F(0)
    for k in range(1,M+1):
        best = None
        for anchor in nodes:
            plane = {id(n):anchor.lower(k,(lo+hi)/2,n) for n in nodes}
            gap = max(cost[k-1]-plane[id(n)][0]-beta*plane[id(n)][1] for n,beta,cost in corners)
            best = gap if best is None else min(best,gap)
        cap = max(cap,best)
    return ceil_units(cap)


def source():
    stored = next(r for r in read(PROOF.name) if r['panel']=='reservoir' and r['index']==39)
    idx = stored['priced']
    assert stored['locations'][str(idx)]['status']=='unresolved'
    parent = next(r for r in read(PUBLIC.name) if r['panel']=='reservoir' and r['index']==39)
    return parent['row'],parent['coarse'],MENU[idx]


def run():
    row,cert,loc = source()
    start=process_time()
    q = row['mass'][loc[0]]
    nodes = {}
    def point(s):
        if s not in nodes:
            assert (len(nodes)+1)*(2*M+3)<20000 and process_time()-start<385
            nodes[s] = Knot(row,cert,loc,s)
        return nodes[s]
    intervals, unresolved = [],[]
    def study(a,b,depth):
        ends = point(a),point(b)
        low = low_cap(ends)
        high = []
        if low<=LIMIT:
            stack=[(LOW_BETA,F(1),0)]
            while stack:
                u,v,level=stack.pop()
                h=high_cap(ends,u,v)
                if h<=LIMIT:
                    high.append([str(u),str(v),h])
                elif level<5 and any(high_cap((n,n),u,v)>LIMIT for n in ends):
                    mid=(u+v)/2
                    stack.extend([(mid,v,level+1),(u,mid,level+1)])
                else:
                    break
            else:
                intervals.append([a,b,low,sorted(high,key=lambda l:F(l[0]))])
                return
        mid=(a+b)//2
        if depth==8 or mid in (a,b) or process_time()-start>370:
            unresolved.append([a,b,low])
        else:
            study(a,mid,depth+1)
            study(mid,b,depth+1)
    study(0,q,0)
    used={s for a,b,_,_ in intervals for s in (a,b)}
    write(FILE,dict(intervals=intervals,unresolved=unresolved,
                    knots={str(s):nodes[s].saved for s in sorted(used)}))
    print('intervals',len(intervals),'rectangles',sum(len(x[3]) for x in intervals),
          'unresolved',len(unresolved),'LPs',len(nodes)*(2*M+3),'CPU',round(process_time()-start,2),flush=True)


def verify():
    row,cert,loc=source()
    out=read(FILE.name)
    points={int(s):Knot(row,cert,loc,int(s),v) for s,v in out['knots'].items()}
    coverage=[]
    for a,b,g,tiles in out['intervals']:
        ends=points[a],points[b]
        assert low_cap(ends)==g<=LIMIT
        last=LOW_BETA
        for u,v,cap in tiles:
            u,v=F(u),F(v)
            assert u==last and u<v and high_cap(ends,u,v)==cap<=LIMIT
            last=v
        assert last==1
        coverage.append((a,b))
    coverage.extend((a,b) for a,b,_ in out['unresolved'])
    last=0
    for a,b in sorted(coverage):
        assert a==last and a<b
        last=b
    assert last==row['mass'][loc[0]]
    print(len(out['intervals']), 'verified intervals;',len(out['unresolved']),'undecided')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['run','verify'])
    if p.parse_args().mode=='run':
        run()
    else:
        verify()
