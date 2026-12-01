"""Prove or disprove a one-read guarantee using only coarse public records."""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
from itertools import accumulate
import json
import sys
from time import perf_counter, process_time

import numpy as np

from absolute import PATH, records, shares, tail_costs
from compromise_verify import Q, UNIT, WEIGHT, weights
from continuum import ceil_units, concave_slopes
from local import M, support
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition, fresh, label, policies, price, transport
from read_one_study import LOCK, TEST, write
from read_one_precision import exact_price, sharpen

PUBLIC = HERE / 'before-read-public.json.gz'
PROOF = HERE / 'before-read.json.gz'
CPU_CAP = 1500
LP_CAP = 90000


def public_inputs():
    output = []
    for case, item in zip(records(), read(PATH.name), strict=True):
        source, index, row, _, _, affine = case
        assert (source,index) == (item['rock'],item['index'])
        if item['optimum_lower'] > LIMIT:
            output.append(('development', source, index, row,
                           dict(individual=affine['individual'], joint=item['proposal']['joint'])))
    # The optimizer only opens the public projection. The two observed-response
    # archives are not consulted when ranking locations or choosing replies.
    for item in read(TEST.name):
        if label(item['bounds']) == 'fail':
            output.append(('reservoir', item['source'], item['index'], item['row'], item['coarse']))
    assert len(output) == 33
    return [dict(panel=p, source=n, index=i,
                 row={k:row[k] for k in ('mass','background','rounding_l1')}, coarse=cert)
            for p,n,i,row,cert in output]


def prefixes(row, individual):
    return [F(support(row['mass'],row['background'],weights(s['z'],k),row['columns']),Q*WEIGHT)
            for k,s in enumerate(individual,1)]


def endpoint(row, cert, query, value, ref):
    sub = condition(row,query,value)
    x = ref['joint']['x'] if ref else transport(cert['joint']['x'],query,sub['mass'][query[0]])
    individual = (ref or cert)['individual']
    return sub, tail_costs(shares(sub,x)), individual


def tangent(profile, lower_prefix):
    # A decreasing sequence of nonnegative slopes prices lower prefixes.
    # Partial summation turns it into one affine lower bound per tail.
    increments = (a-b for a,b in zip(lower_prefix,[F(0),*lower_prefix[:-1]],strict=True))
    terms = ((p-v*v)/(1-v)**2 for v,p in zip(profile,increments,strict=True))
    return [total/k for k,total in enumerate(accumulate(terms),1)]


def interval_cap(left, right):
    caps = [None]*M
    for anchor in (left,right):
        raw = [prefixes(node[0],anchor[2]) for node in (left,right)]
        profile = concave_slopes(raw[0 if anchor is left else 1])
        minorants = [tangent(profile, p) for p in raw]
        for k,(a,b) in enumerate(zip(*minorants,strict=True)):
            excess = max(left[1][k]-a,right[1][k]-b)
            caps[k] = min(caps[k],excess) if caps[k] is not None else excess
    return max(0,ceil_units(max(caps)))


class Location:
    def __init__(self, row, cert, idx, budget):
        self.row, self.cert, self.query = row, cert, MENU[idx]
        self.mass = row['mass'][self.query[0]]
        self.budget = budget
        self.points = {}
        self.nodes = {}

    def point(self, value, refine):
        if value not in self.points:
            sub = condition(self.row,self.query,value)
            bracket,_ = price(sub,self.cert,self.query)
            self.points[value] = [bracket,None]
        bounds, ref = self.points[value]
        if refine and ref is None and bounds[0] <= LIMIT:
            if self.budget['lp']+M+1 > self.budget.get('lp_cap',LP_CAP) or process_time()-self.budget['start'] > self.budget.get('cpu_cap',CPU_CAP):
                return bounds
            sub = condition(self.row,self.query,value)
            _, anchor = price(sub,self.cert,self.query)
            ref = fresh(sub,np.asarray(anchor,dtype=float))
            self.budget['lp'] += M+1
            other,_ = price(sub,ref)
            bounds = [max(bounds[0],other[0]),min(bounds[1],other[1])]
            assert bounds[0] <= bounds[1]
            self.points[value] = [bounds,ref]
            self.nodes.pop(value,None)
        return bounds

    def node(self,s):
        if s not in self.nodes:
            self.nodes[s] = endpoint(self.row,self.cert,self.query,s,self.points[s][1])
        return self.nodes[s]

    def failure(self,s):
        bounds,ref = self.points[s]
        return dict(status='fail',reply=s,lower=bounds[0],ref=ref)

    def sharpen_failure(self, value):
        bounds, ref = self.points[value]
        if ref is None or self.budget['lp']+M+2 > self.budget.get('lp_cap',LP_CAP) or process_time()-self.budget['start'] > self.budget.get('cpu_cap',CPU_CAP):
            return None
        sub = condition(self.row,self.query,value)
        joints,individual = sharpen(sub,ref)
        self.budget['lp'] += M+2
        m,b = [[F(x,Q) for x in sub[k]] for k in ('mass','background')]
        for stronger in joints:
            lower = exact_price(sub,m,b,stronger,extra=individual)[0]
            if lower > LIMIT:
                return dict(status='fail',reply=value,lower=lower,ref=stronger,extra=individual)
        return None

    def solve(self):
        q = self.mass
        probes = list(dict.fromkeys([0,q,q//2,q//4,(3*q)//4]))
        for refined in (False,True):
            for s in probes:
                if self.point(s,refined)[0] > LIMIT:
                    return self.failure(s)
        undecided = sorted((s for s in probes if self.points[s][0][1] > LIMIT),
                           key=lambda s:-self.points[s][0][0])
        if undecided:
            for s in undecided[:2]:
                certificate = self.sharpen_failure(s)
                if certificate is not None:
                    return certificate
            return dict(status='unresolved',reply=undecided[0],bounds=self.points[undecided[0]][0])
        accepted = []
        stack = [(0,q,0)]
        while stack:
            lo,hi,depth = stack.pop()
            cap = interval_cap(self.node(lo),self.node(hi))
            if cap <= LIMIT:
                accepted.append([lo,hi,cap])
                continue
            mid = (lo+hi)//2
            if depth == 9 or mid in (lo,hi) or process_time()-self.budget['start'] > self.budget.get('cpu_cap',CPU_CAP):
                return dict(status='unresolved',interval=[lo,hi],cap=cap)
            bounds = self.point(mid,True)
            if bounds[0] > LIMIT:
                return self.failure(mid)
            if bounds[1] > LIMIT:
                return self.sharpen_failure(mid) or dict(status='unresolved',reply=mid,bounds=bounds)
            stack.extend([(mid,hi,depth+1),(lo,mid,depth+1)])
        used = sorted({s for a,b,_ in accepted for s in (a,b)})
        return dict(status='pass', intervals=sorted(accepted),
                    refs={str(v):self.points[v][1] for v in used})


def run():
    budget = dict(lp=0,start=process_time())
    started = perf_counter()
    fixed = json.loads(LOCK.read_text())['location']
    results = []
    for item in read(PUBLIC.name):
        row,cert = item['row'],item['coarse']
        priced = policies(row,cert['joint'])['priced']
        order = list(dict.fromkeys([priced, fixed, *range(len(MENU))]))
        answers = {}
        timings = {}
        for idx in order:
            tick = process_time()
            if process_time()-budget['start'] > CPU_CAP:
                answers[str(idx)] = dict(status='unresolved',reason='CPU cap')
                continue
            answers[str(idx)] = Location(row,cert,idx,budget).solve()
            timings[idx] = process_time()-tick
        result = {k:item[k] for k in ('panel','source','index')}
        result.update(priced=priced, fixed=fixed, locations=answers)
        results.append(result)
        print(result['panel'],result['source'],result['index'],Counter(x['status'] for x in answers.values()),
              'LPs',budget['lp'],'CPU',round(process_time()-budget['start'],2),flush=True)
        print('selection CPU s, priced/fixed/search-all', *(round(v,3) for v in (timings.get(priced,0),timings.get(fixed,0),sum(timings.values()))),flush=True)
        write(PROOF,results)
    print('total LPs',budget['lp'],'CPU',round(process_time()-budget['start'],3),
          'wall',round(perf_counter()-started,3),flush=True)


def summary():
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['panel','source','index','priced','fixed','guaranteed_locations','excluded_locations','unresolved_locations'])
    for r in read(PROOF.name):
        items = r['locations']
        counts = Counter(v['status'] for v in items.values())
        writer.writerow([r['panel'],r['source'],r['index'],items[str(r['priced'])]['status'],
                         items[str(r['fixed'])]['status'],*(counts[k] for k in ('pass','fail','unresolved'))])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['public','run','summary'])
    mode = p.parse_args().mode
    if mode == 'public':
        write(PUBLIC,public_inputs())
    elif mode == 'run':
        run()
    else:
        summary()
