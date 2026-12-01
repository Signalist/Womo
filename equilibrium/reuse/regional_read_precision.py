"""Prove how binning a local reply affects the two conditional pressure optima."""
import csv
from fractions import Fraction as F
from math import ceil, floor
from time import process_time

import numpy as np

from absolute import tail_costs
from compromise import Program
from compromise_verify import ALLOCATION, POINT, Q, UNIT, WEIGHT, weights
from local import COLS
from pressure_gap import HERE
from read_one import LIMIT, MENU
from regional_mesh import materials, refined

BITS = (4, 6, 8, 10, 12, 14, 16)


def reprice(row, group, column, interval, raw, fit, k):
    """Enclose the optimum of one pressure objective over the full read interval."""
    low, high = interval
    mass, background = raw if raw is not None else (
        [F(v,Q) for v in row['mass']], [F(v,Q) for v in row['background']])
    points = [F(v,POINT) for v in fit['t']]
    mix = [F(v,k*WEIGHT) for v in weights(fit['z'],k)]
    slopes = [2*w/(2-p)**2 for w,p in zip(mix,points,strict=True)]
    plane = sum(s*b-w*(p/(2-p))**2 for s,b,w,p in zip(slopes,background,mix,points,strict=True))
    hits = list(background)
    offset = 0
    for j, (cols,m,q) in enumerate(zip(COLS,mass,row['mass'],strict=True)):
        prices = {c:slopes[c]+slopes[c+1] for c in cols}
        allocated = list(fit['x'][offset:offset+len(cols)])
        assert min(allocated)>=0 and sum(allocated)==q*ALLOCATION
        offset += len(cols)
        fractions = [F(v,q*ALLOCATION) for v in allocated] if q else [F(1)]+[F(0)]*(len(cols)-1)
        if j == group:
            idx = cols.index(column)
            cheapest = min(v for c,v in prices.items() if c!=column)
            extra = prices[column]-cheapest
            plane += m*cheapest
            derivative = m*extra
            originally = fractions[idx]
            clipped = max(low,min(high,originally))
            if clipped != originally:
                if originally == 1:
                    fractions = [F(0)]*len(cols)
                    fractions[(idx+1)%len(cols)] = 1-clipped
                else:
                    fractions = [v*(1-clipped)/(1-originally) for v in fractions]
                fractions[idx] = clipped
            assert low<=fractions[idx]<=high
        else:
            plane += m*min(prices.values())
        assert sum(fractions)==1 and min(fractions)>=0
        for c,v in zip(cols,fractions,strict=True):
            hits[c] += m*v
            hits[c+1] += m*v
    assert offset==len(fit['x'])
    upper = tail_costs([h/2 for h in hits])[k-1]
    lower = plane+min(low*derivative,high*derivative)
    assert lower<=upper
    return (floor(lower*UNIT),ceil(upper*UNIT)), (plane,derivative)


def fit_interval(row, location, interval, raw_fields, k, budget, *, lines=None):
    group, column = location
    intervals = {}
    for assembly, raw in raw_fields.items():
        program = Program(row)
        if raw is not None:
            mass, background = raw
            program.active_mass = np.array(mass,dtype=float)[program.keep]
            program.background = np.array(background,dtype=float)
            lo = program.background.copy()
            hi = lo.copy()
            for cols,m in zip(COLS,mass,strict=True):
                hits = np.asarray([[j in (c,c+1) for c in cols] for j in range(len(lo))])
                lo += float(m)*hits.min(axis=1)
                hi += float(m)*hits.max(axis=1)
            program.lo,program.hi = lo,hi
        anchors = []
        lower, upper = 0, UNIT
        for _ in range(3):
            cert, hits = program.solve(np.array([k]), None, 16, anchors or None,
                                       read_bin=(group,column,*interval))
            (low, high), line = reprice(row,group,column,interval,raw,cert,k)
            if lines is not None:
                lines[assembly].append(line)
            lower,upper = max(lower,low),min(upper,high)
            if upper-lower<=1000:
                break
            anchors.append(hits)
        budget['lp'] += program.calls
        assert lower<=upper and budget['lp']<=budget['limit'] and process_time()-budget['start']<=budget['seconds']
        intervals[assembly] = lower,upper
    return intervals


def analytic_check():
    for bins in (4,8,16):
        for center in [F(j,64) for j in range(65)]:
            def value(x):
                return (x-center)**2+F(2,7)
            def minimum(a,b):
                return value(min(b,max(a,center)))
            ranges = []
            for j in range(bins):
                a,b = F(j,bins),F(j+1,bins)
                ranges.append(max(value(a),value(b))-minimum(a,b))
            assert max(ranges)==max(value(0)-minimum(0,F(1,bins)),
                                    value(1)-minimum(1-F(1,bins),1))


def caps():
    with (HERE/'regional-mesh.csv').open() as f:
        result = {(r['site'],int(r['grid']),int(r['column'])):int(r['joint_upper'])
                  for r in csv.DictReader(f)}
    with (HERE/'regional-bolstern.csv').open() as f:
        result.update({('Bolstern',32,29 if r['read']=='59' else 31):int(r['upper'])
                       for r in csv.DictReader(f) if r['tile']=='47'})
    from regional_holdout import sources
    for key,_,_,_,rule in sources():
        result['Descalvado',32,29 if key[-1]==59 else 31] = max(rule['proof']['checked'].values())
    assert len(result)==12 and all(v<=LIMIT for v in result.values())
    return result


def table_entry(row,raw,location,policy,budget):
    endpoints = [[fit_interval(row,location,(F(j),F(j)),raw,k,budget) for j in (0,1)] for k in (1,2)]
    for bits in BITS:
        width = F(1,2**bits)
        sides = [(F(0),width),(1-width,F(1))]
        lower = {name:0 for name in raw}
        upper = {name:0 for name in raw}
        for k,(left,right) in enumerate(endpoints,1):
            for exact,side in zip((left,right),sides,strict=True):
                around = fit_interval(row,location,side,raw,k,budget)
                for name in raw:
                    lower[name] = max(lower[name],exact[name][0]-around[name][1])
                    upper[name] = max(upper[name],exact[name][1]-around[name][0])
        info_lower = min(lower.values())
        info_upper = max(upper.values())
        shared_upper = policy+info_upper
        if info_lower > LIMIT:
            status = 'threshold exceeded'
        elif shared_upper <= LIMIT:
            status = 'shared policy sufficient'
        elif info_upper <= LIMIT:
            status = 'scalar information sufficient'
        else:
            status = 'unclassified'
        yield dict(bits=bits, information_lower=info_lower,information_upper=info_upper,
                   shared_upper=shared_upper,policy_upper=policy,status=status)


def main():
    budget = dict(start=process_time(), lp=0, limit=9000, seconds=480)
    analytic_check()
    policy_caps = caps()
    entries = []
    for site, material in materials():
        for factor in (1,2,4):
            row,raw,_ = refined(material,factor)
            for rid,col in ((59,29),(61,31)):
                grid = 32*factor
                key = site,grid,col
                results = list(table_entry(row,raw,MENU[rid],policy_caps[key],budget))
                entries.extend(dict(site=site,grid=grid,column=col,**entry) for entry in results)
                print(site,grid,col,budget['lp'],
                      [(r['bits'],r['status']) for r in results],flush=True)
    assert len(entries)==84
    with (HERE/'regional-read-precision.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(entries[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(entries)
    print('CPU',round(process_time()-budget['start'],2),'LP',budget['lp'])


if __name__ == '__main__':
    main()
