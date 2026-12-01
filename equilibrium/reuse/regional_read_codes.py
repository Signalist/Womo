"""Bound the minimum number of nonuniform interval codes for two pressure reports."""
import argparse
import csv
from bisect import bisect_right
from fractions import Fraction as F
from math import ceil, floor
from struct import Struct
from time import process_time

import numpy as np

from pressure_gap import HERE, UNIT, read
from read_one import LIMIT, MENU
from read_one_study import write
from regional_mesh import materials, refined
from regional_read_compile import STEP
from regional_read_precision import fit_interval

GRID = 256
KNOTS = 32


def hull(lines):
    """Exact maximum of supporting lines, sorted by the reply where each wins."""
    parallel = {}
    for intercept, slope in lines:
        parallel[slope] = max(intercept, parallel.get(slope, intercept))
    starts, pieces = [], []
    for slope, intercept in sorted(parallel.items()):
        while pieces:
            old, old_slope = pieces[-1]
            meet = (old-intercept)/(slope-old_slope)
            if len(starts)==1 or meet>starts[-1]:
                break
            starts.pop()
            pieces.pop()
        starts.append(meet if pieces else None)
        pieces.append((intercept,slope))
    interior = starts[1:]

    def value(t):
        intercept,slope = pieces[bisect_right(interior,t)]
        return intercept+slope*t

    points = [F(0),F(1)]+[x for x in interior if 0<x<1]
    turn = min(points,key=value)
    return value, turn


def curve(fits, lines, name):
    lower, turn = hull(lines)
    low, high = [], []
    for j in range(GRID+1):
        t = F(j,GRID)
        segment = min(int(t*KNOTS),KNOTS-1)
        h = t*KNOTS-segment
        upper = (1-h)*fits[segment][name][1]+h*fits[segment+1][name][1]
        low.append(floor(UNIT*lower(t)))
        high.append(ceil(upper))
    assert all(a<=b for a,b in zip(low,high,strict=True))
    return dict(assembly=name, low=low, high=high,
                turn=str(turn*GRID), minimum=floor(UNIT*lower(turn)))


def load_curves():
    budget = dict(start=process_time(), lp=0, limit=7200, seconds=240)
    rows = []
    for site, material in materials():
        for factor in (1,2,4):
            row, raw, _ = refined(material,factor)
            for rid,col in ((59,29),(61,31)):
                curves = []
                for k in (1,2):
                    lines = {name:[] for name in raw}
                    knots = [F(j,KNOTS) for j in range(KNOTS+1)]
                    fits = [fit_interval(row,MENU[rid],(t,t),raw,k,budget,lines=lines) for t in knots]
                    curves.extend(dict(k=k,**curve(fits,planes,name)) for name,planes in lines.items())
                rows.append(dict(site=site, grid=32*factor, column=col, curves=curves))
                print(site,32*factor,col,budget['lp'],flush=True)
    assert len(rows)==12
    write(HERE/'regional-code-envelopes.json.gz',dict(rows=rows,lp=budget['lp']))
    print('Envelope fitting CPU seconds',round(process_time()-budget['start'],2))


class Oscillation:
    def __init__(self, rows, retention=F(1), *, pad=0):
        self.retention = retention
        self.pad = pad
        assert 0<=pad<=GRID
        assert 0<retention<=1 and retention.denominator<10**6
        curves = [c for r in rows for c in r['curves']]
        self.low = np.array([c['low'] for c in curves],dtype=np.int64)
        self.high = np.array([c['high'] for c in curves],dtype=np.int64)
        self.minimum = np.array([c['minimum'] for c in curves],dtype=np.int64)
        self.turn_floor = np.array([floor(F(c['turn'])) for c in curves])
        self.turn_ceil = np.array([ceil(F(c['turn'])) for c in curves])
        self.labels = [(r['site'],r['grid'],r['column'],c['k'],c['assembly'])
                       for r in rows for c in r['curves']]

    def difference(self, hi, lo, *, outward):
        alpha = self.retention
        gap = (UNIT+hi)*alpha.denominator-(UNIT+lo)*alpha.numerator
        if outward:
            gap += alpha.denominator-1
        return gap//alpha.denominator

    def domain(self,left,right):
        return max(0,left-self.pad),min(GRID,right+self.pad)

    def upper(self, left, right):
        left,right = self.domain(left,right)
        low = np.minimum(self.low[:,left],self.low[:,right])
        includes_min = (left<=self.turn_floor)&(self.turn_ceil<=right)
        lo = np.where(includes_min,self.minimum,low)
        hi = self.high[:,left:right+1].max(axis=1)
        return int(max(self.difference(hi,lo,outward=True))), lo

    def failing(self, left, right):
        left,right = self.domain(left,right)
        hi = np.maximum(self.low[:,left],self.low[:,right])
        lo = self.high[:,left:right+1].min(axis=1)
        gaps = self.difference(hi,lo,outward=False)
        pos = int(np.argmax(gaps))
        return int(gaps[pos]), self.labels[pos]

    def cover(self):
        cuts = [0]
        while cuts[-1]<GRID:
            left = cuts[-1]
            if self.upper(left,left+1)[0]>LIMIT:
                return []
            lo,hi = left+1,GRID+1
            while hi-lo>1:
                middle = (lo+hi)//2
                if self.upper(left,middle)[0]<=LIMIT:
                    lo = middle
                else:
                    hi = middle
            cuts.append(lo)
        return cuts

    def pack(self):
        witnesses = []
        left = 0
        while left<GRID and self.failing(left,GRID)[0]>LIMIT:
            lo,hi = left,GRID
            while hi-lo>1:
                middle = (lo+hi)//2
                if self.failing(left,middle)[0]>LIMIT:
                    hi = middle
                else:
                    lo = middle
            gap,label = self.failing(left,hi)
            witnesses.append(dict(left=left,right=hi,gap=gap,case=label))
            left=hi
        return witnesses


def record(rows):
    estimator = Oscillation(rows)
    cuts = estimator.cover()
    witnesses = estimator.pack()
    lower = len(witnesses)+1
    upper = len(cuts)-1 if cuts else None
    assert upper is None or lower<=upper
    cap = max((estimator.upper(a,b)[0] for a,b in zip(cuts,cuts[1:])),default=None)
    if cap is not None:
        assert cap<=LIMIT
    result = dict(lower=lower,upper=upper,cuts=cuts,witnesses=witnesses,cap=cap)
    for bits in (4,5,6):
        stride = GRID//2**bits
        intervals = [(a,a+stride) for a in range(0,GRID,stride)]
        result[f'uniform{bits}_lower'] = max(estimator.failing(a,b)[0] for a,b in intervals)
        result[f'uniform{bits}_upper'] = max(estimator.upper(a,b)[0] for a,b in intervals)
    return result


def compile_common(rows, cuts, *, retention=F(1), pad=0, filename="regional-code-tables.bin"):
    # Internal cut indices fit in one byte. The endpoints and dimensions are public.
    payload = bytearray(cuts[1:-1])
    groups = sorted(rows,key=lambda r:(r['site'],r['grid'],r['column']))
    packing = Struct('<'+str(2*(len(cuts)-1))+'I')
    worst = 0
    for r in groups:
        estimator = Oscillation([r],retention,pad=pad)
        codes = {1:[],2:[]}
        for a,b in zip(cuts,cuts[1:]):
            _, lows = estimator.upper(a,b)
            for k in (1,2):
                mask = [label[3]==k for label in estimator.labels]
                code = max(0,int(min(lows[mask]))//STEP)
                # Confirm the rounded report against the whole upper chord.
                left,right = estimator.domain(a,b)
                high = int(estimator.high[mask,left:right+1].max())
                cap = int(estimator.difference(high,code*STEP,outward=True))
                assert cap<=LIMIT
                worst = max(worst,cap)
                codes[k].append(code)
        words = codes[1]+codes[2]
        packed = packing.pack(*words)
        assert list(packing.unpack(packed))==words
        payload.extend(packed)
    (HERE/filename).write_bytes(payload)
    print('Common payload:',len(cuts)-2,'cut bytes,',packing.size,'bytes per case;',
          len(payload),'total bytes; rounded cap',worst)


def compare():
    rows = read('regional-code-envelopes.json.gz')['rows']
    results = []
    for row in rows+[dict(site='all',grid=0,column=0)]:
        key = {k:row[k] for k in ('site','grid','column')}
        result = record(rows if row['site']=='all' else [row])
        print(key,result['lower'],result['upper'],result['cap'],flush=True)
        results.append(dict(**key,**result))
    compile_common(rows,results[-1]['cuts'])
    write(HERE/'regional-code-proofs.json.gz',results)
    with (HERE/'regional-code-counts.csv').open('w') as f:
        columns = ['site','grid','column','lower','upper','cap']
        columns += [f'uniform{b}_{d}' for b in (4,5,6) for d in ('lower','upper')]
        out = csv.DictWriter(f,fieldnames=columns,extrasaction='ignore',lineterminator='\n')
        out.writeheader()
        out.writerows(results)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--reuse',action='store_true',help='recompute the interval witnesses without fitting')
    if not cli.parse_args().reuse:
        load_curves()
    compare()
