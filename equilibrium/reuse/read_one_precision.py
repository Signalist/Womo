"""Reprice borderline cases on the normalized, unrounded energy readings."""
import csv
import json
from fractions import Fraction as F
from math import floor
import sys

import numpy as np

from absolute import PATH, records, shares, tail_costs
from compromise import Program
from compromise_verify import ALLOCATION, POINT, UNIT, WEIGHT, weights
from continuum import ceil_units, concave_slopes
from fixed_geometry import materials
from local import COLS, M, support
from pressure_gap import read
from read_one import MENU, condition, label, prefix_profile, state, transport
from read_one_study import (DEV, LOCK, ROCKS, TEST, Independent, N, Plenum, nominal_field,
                            rock_windows, windows)
from taper import GROUP, TOP, release


def exact_price(row, mass, background, cert, query=None, extra=None):
    columns = row.get('columns', COLS)
    def costs(s):
        x = s['x']
        if query is not None:
            x = transport(x, query, row['mass'][query[0]])
        y, offset = background.copy(), 0
        for m, q, cols in zip(mass, row['mass'], columns, strict=True):
            values = x[offset:offset+len(cols)]
            assert min(values) >= 0 and sum(values) == q*ALLOCATION
            for w,c in zip(values,cols,strict=True):
                hit = m*(F(w,q*ALLOCATION) if q else int(c==cols[0]))
                y[c] += hit
                y[c+1] += hit
            offset += len(cols)
        assert offset == len(x)
        return tail_costs(y)
    prefix = [support(mass,background,weights(s['z'],k),columns)/WEIGHT
              for k,s in enumerate(cert['individual'],1)]
    profile = tail_costs(concave_slopes(prefix))
    joint = cert['joint']
    value = costs(joint)
    hi = ceil_units(max(a-b for a,b in zip(value,profile,strict=True)))
    g, sub = [F(0)]*M, F(0)
    for k,p,z in joint['mixture']:
        p = F(p, WEIGHT)
        alt = min(value[k-1], costs(cert['individual'][k-1])[k-1])
        if extra is not None:
            alt = min(alt,costs(extra[k-1])[k-1])
        sub += p*alt
        for j,w in enumerate(weights(z,k)):
            g[j] += p*F(w,k*WEIGHT)
    t = [F(a,POINT) for a in joint['t']]
    assert sum(g) == 1 and max(t) < 1
    slopes = [w/(1-v)**2 for w,v in zip(g,t,strict=True)]
    intercept = -sum(w*(v/(1-v))**2 for w,v in zip(g,t,strict=True))
    lo = max(0,floor(UNIT*(intercept+support(mass,background,slopes,columns)-sub)))
    assert lo <= hi
    return [lo,hi]


def native(field, query):
    raw = list(map(F.from_float,release(field)))
    total = sum(raw)
    assert abs(total-1) < F(1,10**8)
    mass, b = raw[:-M],raw[-M:]
    if query is not None:
        g,c = query
        cells = TOP & (GROUP.reshape(field.shape)==g)
        measured = sum(map(F.from_float,field[:,c][cells[:,c]]))
        assert 0 <= measured <= mass[g]
        mass[g] -= measured
        b[c] += measured
        b[c+1] += measured
    return [v/total for v in mass], [v/total for v in b]


def sharpen(row, cert):
    p = Program(row)
    anchor = np.asarray(shares(row,cert['joint']['x']),dtype=float)
    individual, targets = [], []
    for k,s in enumerate(cert['individual'],1):
        initial = np.asarray(shares(row,s['x']),dtype=float)
        alt, _ = p.solve(np.array([k]),None,48,initial,inverse_contrast=1)
        individual.append(alt)
        targets.append(float(tail_costs(shares(row,alt['x']))[k-1]))
    joints = []
    for target in (targets,np.asarray(prefix_profile(row, cert['individual']),dtype=float)):
        s,_ = p.solve(np.arange(1,M+1),target,48,anchor,inverse_contrast=1)
        joints.append(dict(individual=cert['individual'],joint=s))
    return joints,individual


def audit(row, cert, material, selections):
    fields = [nominal_field(engine,material)[1] for engine in (Independent(N),Plenum())]
    for name, idx, item in selections:
        query = None if idx is None else MENU[idx]
        current = row if query is None else condition(row,query,item['value'])
        candidates = [(cert,query,None)]
        if item.get('refined') is not None:
            candidates.append((item['refined'],None,None))
        if label(item['bounds']) == 'unresolved':
            assert query is None
            joints,individual = sharpen(current,cert)
            candidates.extend((s,None,individual) for s in joints)
        for engine,field in zip(('head','flux'),fields,strict=True):
            m,b = native(field,query)
            intervals = [exact_price(current,m,b,s,q,extra) for s,q,extra in candidates]
            bounds = [max(v[0] for v in intervals),min(v[1] for v in intervals)]
            assert bounds[0] <= bounds[1]
            yield [name,engine,*bounds,label(bounds)]


def main():
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['panel','source','index','policy','assembly','lower','upper','decision'])
    dev = {(r['source'],r['index']):r for r in read(DEV.name)}
    fixed = json.loads(LOCK.read_text())['location']
    for entry, mat, absolute in zip(records(),materials(),read(PATH.name),strict=True):
        key = mat[:2]
        if key not in dev:
            continue
        r = dev[key]
        picks = [(name,idx,r['reads'][idx]) for name,idx in dict(**r['policy'],fixed=fixed).items()
                 if r['reads'][idx]['physical']=='unresolved']
        if picks:
            row = state(nominal_field(Independent(N),mat[-1])[1])
            cert = dict(individual=entry[-1]['individual'],joint=absolute['proposal']['joint'])
            for result in audit(row,cert,mat[-1],picks):
                out.writerow(['development',*key,*result])
    for path,panel,mats in [(TEST,'holdout',windows()),(ROCKS,'rocks',rock_windows())]:
        for r,mat in zip(read(path.name),mats,strict=True):
            assert (r['source'],r['index'],r['material_hash']) == mat[:3]
            picks = [('coarse',None,r)] if r['physical']=='unresolved' else []
            for name,idx in r['policy'].items():
                v=r['reads'][str(idx)]
                if v['physical']=='unresolved':
                    picks.append((name,idx,v))
            if picks:
                for result in audit(r['row'],r['coarse'],mat[-1],picks):
                    out.writerow([panel,*mat[:2],*result])


if __name__ == '__main__':
    main()
