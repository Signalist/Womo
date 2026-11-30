"""Certify an additive minimax control using only linear hit shares, then price it in pressure."""
import argparse
import gzip
import json
from time import process_time

import numpy as np

from compromise import Program
from compromise_controls import inputs, regret
from compromise_verify import (HERE, M, NESTED, Q, UNIT, WEIGHT, allocation, ceil_div,
                               weights)
from local import loads, support


def linear_tails(mass,b,x):
    raw = sorted(loads(mass,b,x),reverse=True)
    prefix = 0
    highs = []
    for k,v in enumerate(raw,1):
        prefix += v
        highs.append(ceil_div(UNIT*prefix,k*Q*x['denominator']))
    return highs


def scalar_bounds(mass,b,k,cert):
    z = weights(cert['z'],k)
    lo = UNIT*support(mass,b,z)//(Q*sum(z))
    hi = linear_tails(mass,b,allocation(cert['x']))[k-1]
    assert lo <= hi
    return lo, hi


def evaluate(row, opt, rec):
    if rec['type']=='common':
        assert opt['type']=='common'
        return [0,0],[0,0]
    if rec['type']=='fallback':
        return [0,UNIT],regret(row['mass'],row['background'],row['arms']['full']['allocation'],opt['tail_bounds'])
    mass,b = row['mass'],row['background']
    assert len(rec['individual'])==M
    bounds = [scalar_bounds(mass,b,k,s) for k,s in enumerate(rec['individual'],1)]
    joint = rec['joint']
    x = allocation(joint['x'])
    upper = max(v-lower for v,(lower,_) in zip(linear_tails(mass,b,x),bounds,strict=True))
    combo = [0]*M
    sub = total = 0
    seen = set()
    for k,p,z in joint['mixture']:
        assert k not in seen and 1<=k<=M and 0<p<=WEIGHT
        seen.add(k)
        total += p
        sub += p*bounds[k-1][1]
        for j,w in enumerate(weights(z,k)):
            combo[j] += (NESTED//k)*p*w
    assert total==WEIGHT
    lower = max(0,UNIT*support(mass,b,combo)//(Q*sum(combo))-ceil_div(sub,WEIGHT))
    assert lower<=upper
    return [lower,upper],regret(mass,b,x,opt['tail_bounds'])


def solve(row):
    p = Program(row)
    individuals,targets = [],[]
    for k in range(1,M+1):
        s,_ = p.solve(np.array([k]),None,0,affine=True)
        s.pop('t')
        individuals.append(s)
        bounds = scalar_bounds(p.mass,p.b,k,s)
        targets.append(sum(bounds)/(2*UNIT))
    joint,_ = p.solve(np.arange(1,M+1),targets,0,affine=True)
    joint.pop('t')
    return dict(type='affine',individual=individuals,joint=joint)


def main(check):
    path = HERE/'compromise-affine.json.gz'
    if check:
        with gzip.open(path,'rt') as stream:
            stored = json.load(stream)['rows']
        for (row,opt),rec in zip(inputs(),stored,strict=True):
            assert (row['rock'],row['i'])==(rec['rock'],rec['i'])
            assert evaluate(row,opt,rec)==(rec['linear'],rec['physical'])
        print('Verified 144 affine controls against the physical objectives.')
        return
    start=process_time()
    out=[]
    for row,opt in inputs():
        if opt['type']=='common':
            rec=dict(type='common')
        elif process_time()-start>=148:
            rec=dict(type='fallback',reason='CPU cap')
        else:
            try:
                rec=solve(row)
            except RuntimeError as exc:
                rec=dict(type='fallback',reason=str(exc))
        rec.update(rock=row['rock'],i=row['i'])
        rec['linear'],rec['physical']=evaluate(row,opt,rec)
        out.append(rec)
    data=dict(cpu_s=process_time()-start,rows=out)
    archive=gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0)
    assert len(archive)<=8*1024**2
    path.write_bytes(archive)
    main(True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
