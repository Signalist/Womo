"""Check whether the pressure cut locations transfer to windows excluded from their fit."""
import csv
from bisect import bisect_right
from fractions import Fraction as F
from math import ceil, floor
from time import process_time

import numpy as np

from compromise import Program
from local import COLS, Q
from pair_transfer import Independent, N, Plenum, sections
from pressure_gap import HERE, UNIT, read
from read_one import LIMIT, MENU
from read_one_study import write
from regional_bolstern import tiles as bolstern_tiles
from regional_holdout import tiles as herten_tiles
from regional_read_codes import GRID, hull
from regional_read_precision import reprice
from regional_rocks import core_data, fields


def cohort():
    for name, idx, rank, y, x, digest, material in herten_tiles():
        if rank in (6,21):
            yield ('Herten',name,idx,y,x,digest),material
    for idx,y,x,digest,material in bolstern_tiles():
        if idx in range(1,46,4):
            yield ('Bolstern','section',idx,y,x,digest),material
    for core in ('doddington','ketton','estaillades'):
        volume, digest = core_data(core)
        archive = read('pair-rocks.json.gz')
        assert digest==archive['hashes'][core]
        hashes = {r['index']:r['sha256'] for r in archive['rows'] if r['core']==core}
        for idx,z,digest,material in sections(volume):
            if idx in (1,5,9,13):
                assert hashes[idx]==digest
                yield (core,'ct',idx,z,0,digest),material


def arms():
    for name, retention, n in (
        ('regional-code-tables.bin',F(1),37),
        ('regional-calibrated-tables.bin',F(9999,10001),57),
    ):
        packet = (HERE/name).read_bytes()
        assert len(packet)==n*(1+8*12)-1
        shared = [F(0),*[F(j,GRID) for j in packet[:n-1]],F(1)]
        assert len(shared)==n+1 and list(sorted(set(shared)))==shared
        yield 'shared'+str(n),retention,shared
        yield 'uniform'+str(n),retention,[F(j,n) for j in range(n+1)]
        yield 'uniform64_at'+str(n),retention,[F(j,64) for j in range(65)]


def propose(row, raw, location, k, t, budget):
    group, column = location
    program = Program(row)
    lo, hi = {n:0 for n in raw}, {n:UNIT for n in raw}
    lines = {n:[] for n in raw}
    anchors = []
    for _ in range(3):
        certificate, hits = program.solve(np.array([k]),None,16,anchors or None,
                                          read_bin=(group,column,t,t))
        for name, field in raw.items():
            (lower,upper), line = reprice(row,group,column,(t,t),field,certificate,k)
            lo[name],hi[name] = max(lo[name],lower),min(hi[name],upper)
            lines[name].append(line)
        if max(hi[n]-lo[n] for n in raw)<=10000:
            break
        anchors.append(hits)
    budget['lp'] += program.calls
    assert budget['lp']<=10800 and process_time()-budget['start']<=360
    return hi,lines


class Bounds:
    def __init__(self, saved, field):
        self.knots = sorted(saved)
        self.primal = [saved[t][0][field] for t in self.knots]
        all_lines = [line for t in self.knots for line in saved[t][1][field]]
        self.lower,self.turn = hull(all_lines)

    def upper(self, t):
        i = min(bisect_right(self.knots,t)-1,len(self.knots)-2)
        a,b = self.knots[i:i+2]
        x = (t-a)/(b-a)
        return ((1-x)*self.primal[i]+x*self.primal[i+1])/UNIT

    def oscillation(self, a, b, retention):
        lo_edge = max(self.lower(a),self.lower(b))
        hi_edge = max(self.upper(a),self.upper(b))
        # Convexity bounds the largest value by the endpoints. Inspect a handful
        # of feasible chords for the lower witness on the smallest value.
        turn = max(a,min(self.turn,b))
        min_lower = self.lower(turn)
        i,j = bisect_right(self.knots,a),bisect_right(self.knots,b)
        upper_points = [self.upper(a),self.upper(b),self.upper(turn)]
        upper_points.extend(F(z,UNIT) for z in self.primal[i:j])
        loss = 1-retention
        return (max(0,floor(UNIT*(lo_edge-retention*min(upper_points)+loss))),
                ceil(UNIT*(hi_edge-retention*min_lower+loss)))


def score(saved, assemblies, alternatives):
    versions = {k:[Bounds(points,n) for n in assemblies] for k,points in saved.items()}
    results = {}
    for name,retention,cuts in alternatives:
        intervals = list(zip(cuts,cuts[1:]))
        worst_low = 0
        worst_high = (-1,None)
        for k, candidates in versions.items():
            for a,b in intervals:
                lo,hi = zip(*(m.oscillation(a,b,retention) for m in candidates),strict=True)
                worst_low = max(worst_low,min(lo))
                worst_high = max(worst_high,(max(hi),(k,a,b)))
        bound, bin_witness = worst_high
        result = ('failed' if worst_low>LIMIT else 'passed' if bound<=LIMIT else 'unclassified')
        results[name] = dict(status=result,lower=worst_low,upper=bound,bin=bin_witness)
    return results


def sensitivity(row, raw, location):
    """Bound the pressure slope and maximum pressure over all normalized replies."""
    for v in raw.values():
        mass,background = v if v is not None else (
            [F(q,Q) for q in row['mass']],[F(b,Q) for b in row['background']])
        H = max(b+sum(q for q,cols in zip(mass,COLS,strict=True) if j in cols or j-1 in cols)
                for j,b in enumerate(background))
        assert 0<=H<=1
        yield 2*mass[location[0]]/(2-H)**2, 2/(2-H)


def simple_bound(row, raw, location, cuts, retention):
    widest = max(b-a for a,b in zip(cuts,cuts[1:]))
    return ceil(UNIT*max(slope*widest+(1-retention)*peak
                         for slope,peak in sensitivity(row,raw,location)))


def evaluate(row, raw, location, alternatives, budget):
    saved = {k:{F(j,16):propose(row,raw,location,k,F(j,16),budget) for j in range(17)}
             for k in (1,2)}
    initial = score(saved,raw,alternatives)
    results = initial
    for _ in range(4):
        new = {1:set(),2:set()}
        for item in results.values():
            if item['status']=='unclassified':
                k,a,b = item['bin']
                new[k].update(t for t in (a,b) if t not in saved[k])
        additions = {k:sorted(points)[:25-len(saved[k])] for k,points in new.items()}
        if not any(additions.values()):
            break
        for k,points in additions.items():
            for t in points:
                saved[k][t] = propose(row,raw,location,k,t,budget)
        results = score(saved,raw,alternatives)
    return [dict(arm=name, initial=initial[name]['status'], status=d['status'],
                 lower=d['lower'],upper=d['upper'], worst_target=d['bin'][0],
                 worst_left=str(d['bin'][1]),worst_right=str(d['bin'][2]),
                 lipschitz=simple_bound(row,raw,location,cuts,alpha),
                 knots=sum(map(len,saved.values())))
            for name,alpha,cuts in alternatives for d in [results[name]]]


def main():
    budget = dict(start=process_time(),lp=0)
    engines = {'head':Independent(N),'flow':Plenum()}
    alternatives = list(arms())
    out = []
    for identity,material in cohort():
        site,source,idx,y,x,checksum = identity
        row,raw = fields(engines,material)
        for rid,col in ((59,29),(61,31)):
            a = budget['lp']
            rows = evaluate(row,raw,MENU[rid],alternatives,budget)
            out.extend(dict(site=site,source=source,index=idx,y=y,x=x,sha256=checksum,
                            column=col,lp=budget['lp']-a,**r) for r in rows)
        print(site,source,idx,budget['lp'],flush=True)
    assert len(out)==36*2*6
    with (HERE/'regional-code-transfer.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    print('LP',budget['lp'],'CPU',round(process_time()-budget['start'],2))


if __name__=='__main__':
    main()
