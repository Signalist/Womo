"""Replay independently revealed pressure objectives with one window-level factor."""
import argparse
from collections import defaultdict
import csv
from itertools import permutations
from time import perf_counter_ns, process_time

import numpy as np
from scipy.linalg import cho_solve_banded

from heldout_pressure_moments import (CAPS, GAMMA, GUARD, Catalogue, diagonal_controls,
                                      moments_interval, records, reference, refined, two_moment_interval)
from pressure_gap import HERE, read

METHODS = ('direct','field','cg','progressive')
ABLATION = METHODS + ('field-gap','cg-gap','progressive-gap')
ORDERS = tuple(permutations(CAPS[:3]))
OUTPUT = HERE/'cached-pressure-qualification.csv'


def tail(values, k):
    if k == 1:
        return values.max()
    return np.partition(values,-k)[-k:].sum()/k



def cutoff_without_each(values, k):
    largest = np.partition(values, -k-1)[-k-1:]
    cutoff = largest[1:].min()
    return np.where(values>=cutoff, largest[0], cutoff)


def gap_contractions(lo, hi, k):
    """Minimum and maximum contraction scales, multiplied by k."""
    extremes = []
    for values in (hi,lo):
        threshold = cutoff_without_each(values,k)
        extremes.append(np.maximum(hi,threshold)-np.maximum(lo,threshold))
    return tuple(extremes)


def verify_contractions():
    rng = np.random.default_rng(10561)
    for _ in range(100):
        lo = rng.integers(0,9,size=12).astype(float)
        hi = lo+rng.integers(0,7,size=12)
        for k in (1,2,4):
            down,up = gap_contractions(lo,hi,k)
            old = tail(hi,k)-tail(lo,k)
            for i in range(len(lo)):
                a,b = lo.copy(),hi.copy()
                for exact in (lo[i], (lo[i]+hi[i])/2, hi[i]):
                    a[i] = b[i] = exact
                    reduction = k*(old-tail(b,k)+tail(a,k))
                    assert down[i]-1e-9<=reduction<=up[i]+1e-9
                    if exact == lo[i]:
                        assert abs(reduction-down[i])<1e-9
                    if exact == hi[i]:
                        assert abs(reduction-up[i])<1e-9


def requests(caps):
    for i,cap in enumerate(caps):
        for k in (1,2) if i%2==0 else (2,1):
            yield k,cap


class Window:
    def __init__(self, catalogue, material, method):
        self.catalogue, self.material = catalogue,material
        self.gap_priority = method.endswith('-gap')
        self.method = method.removesuffix('-gap')
        self.rhs = self.exact = self.third = 0
        self.stage = np.zeros(len(catalogue.mask),dtype=np.int8)
        self.saved = {}
        self.history = []
        if method == 'direct':
            self.nominal = catalogue.flow.pressure(material)
            self.lo = np.full(len(catalogue.mask),1-GUARD)
            self.hi = np.full(len(catalogue.mask),2+GUARD)
        else:
            factor,u0,hit = catalogue.prepare(material)
            self.factor, self.u0, self.hit = factor,u0,hit
            self.nominal = u0[0]
            self.lo = 1/(1-hit/2)-GUARD
            self.hi = 1+hit+GUARD
        self.initial = self.lo.copy(), self.hi.copy()

    def refine(self, j):
        c, m = self.catalogue, self.material
        phase = self.stage[j]
        if self.method in ('direct','field') or phase == 2:
            exact = c.flow.pressure(m*c.mask[j])/self.nominal
            self.lo[j] = self.hi[j] = exact
            self.exact += 1
            self.stage[j] = 3
            self.saved.pop(j,None)
            return

        first = GAMMA*self.hit[j]
        if phase == 0:
            residual = c.apply_update(j,self.u0,m)
            z = cho_solve_banded((self.factor,True),residual,check_finite=False)
            self.rhs += 1
            second = residual@z/self.nominal
            if self.method == 'progressive':
                self.saved[j] = z,second
                self.stage[j] = 1
                self.interval(j,*two_moment_interval(first,second))
                return
        else:
            z,second = self.saved.pop(j)

        bz = c.apply_update(j,z,m)
        third = z@bz/self.nominal
        self.third += 1
        self.stage[j] = 2
        if self.method == 'progressive':
            self.interval(j,*moments_interval(first,second,third))
        elif second-third > 1e-15:
            step = second/(second-third)
            residual_after = (1-step)*residual+step*bz
            image = cho_solve_banded((self.factor,True),residual_after,check_finite=False)
            self.rhs += 1
            lower_tail = max(0,residual_after@image/self.nominal)
            center = 1+first+step*second
            self.interval(j,center+lower_tail,center+lower_tail/(1-GAMMA))

    def interval(self, j, lo, hi):
        self.lo[j] = max(self.lo[j],lo-GUARD)
        self.hi[j] = min(self.hi[j],hi+GUARD)
        self.history.append((int(j),self.lo[j],self.hi[j]))

    def reply(self, k, cap):
        while tail(self.lo,k)<=cap<tail(self.hi,k):
            assert np.any(self.stage<3)
            score = (sum(gap_contractions(self.lo,self.hi,k)) if self.gap_priority else self.hi)
            choice = int(np.argmax(np.where(self.stage<3,score,-np.inf)))
            self.refine(choice)
        return tail(self.hi,k)<=cap


def timed(catalogue, material, method, caps):
    begin = perf_counter_ns()
    state = Window(catalogue,material,method)
    outcomes = []
    free = 0
    for k,cap in requests(caps):
        before = state.exact+state.rhs+state.third
        outcomes.append(state.reply(k,cap))
        free += state.exact+state.rhs+state.third==before
    return state,outcomes,free,perf_counter_ns()-begin


def check(state, outcomes, caps, truth):
    head,flow = map(np.asarray,truth)
    lo,hi = state.initial
    low,high = np.minimum(head,flow),np.maximum(head,flow)
    assert np.all(lo<=low) and np.all(hi>=high)
    for i,a,b in state.history:
        assert a<=low[i]<=high[i]<=b
    assert np.all(state.lo<=low+GUARD) and np.all(state.hi>=high-GUARD)
    for (k,cap),verdict in zip(requests(caps),outcomes,strict=True):
        assert (tail(head,k)<=cap)==(tail(flow,k)<=cap)==verdict


def summarize(rows, methods):
    for n in (32,64):
        print(n)
        by_order = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if int(row['size'])==n:
                by_order[row['method'],row['order']][row['sha256']].append(row)
        for method in methods:
            order_times = []
            total_work = np.zeros(4,dtype=int)
            for order in range(len(ORDERS)):
                by_case = by_order[method,order]
                order_times.append(sum(np.median([int(r['elapsed_ns']) for r in values])
                                       for values in by_case.values())/1e9)
                for values in by_case.values():
                    total_work += [int(values[0][key]) for key in ('factor_rhs','exact','third','cached_only')]
            print(method,'seconds',round(sum(order_times),6),
                  'per-order seconds',[round(t,6) for t in order_times], 'work',total_work.tolist())


def replay(verify,ablation):
    diagonal_controls()
    verify_contractions()
    methods = ABLATION if ablation else METHODS
    archive = HERE/'cached-pressure-order-ablation.csv' if ablation else OUTPUT
    start = process_time()
    references = {row['sha256']:row for row in read('heldout-pressure-truth.json.gz')}
    catalogue = {n:Catalogue(n) for n in (32,64)}
    stored = {}
    if verify:
        with archive.open() as stream:
            stored = {(int(r['size']),r['sha256'],int(r['order']),r['method']):r
                      for r in csv.DictReader(stream) if r['repeat']=='0'}
    counts = defaultdict(int)
    rows = []
    for source,y,x,digest,base,_ in records():
        index = counts[source]
        counts[source] += 1
        for n in (32,64) if refined(source,index) else (32,):
            material = base if n==32 else base.repeat(2,axis=0).repeat(2,axis=1)
            truth = reference(n,material,references[digest],catalogue[n])
            for order,caps in enumerate(ORDERS):
                for repeat in range(1 if verify else 3):
                    shift = (index+order+repeat)%len(methods)
                    for method in methods[shift:]+methods[:shift]:
                        result,outcomes,free,elapsed = timed(catalogue[n],material,method,caps)
                        check(result,outcomes,caps,truth)
                        payload = dict(status=''.join(str(int(v)) for v in outcomes),nominal=1,
                                       factor_rhs=result.rhs,exact=result.exact,third=result.third,cached_only=free)
                        if verify:
                            old = stored.pop((n,digest,order,method))
                            assert all(str(v)==old[k] for k,v in payload.items())
                        rows.append(dict(size=n,source=source,y=y,x=x,sha256=digest,order=order,
                                         repeat=repeat,method=method,elapsed_ns=elapsed,**payload))
            assert process_time()-start<180,'frozen local CPU budget reached'
    assert len(rows)==96*6*len(methods)*(1 if verify else 3) and not stored
    if not verify:
        with archive.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        summarize(rows,methods)
    print('Validated',len(rows),'request sequences in',round(process_time()-start,2),'CPU seconds')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true',help='Recompute outcomes without rewriting archived times')
    parser.add_argument('--ablation',action='store_true',help='Run the registered candidate ordering test')
    args = parser.parse_args()
    replay(args.verify,args.ablation)
