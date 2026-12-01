"""Deliver one witness, objective-specific witnesses, or two scalar pressure bounds."""
import argparse
from fractions import Fraction as F
from math import floor
from pathlib import Path
from struct import pack, unpack
from time import perf_counter, process_time

import numpy as np

from absolute import tail_costs
from compromise import Program
from compromise_verify import ALLOCATION, POINT, UNIT, WEIGHT, weights
from continuum import ceil_units
from development import proposals, section, volume
from fixed_geometry import nominal_field
from hit_packet import hit_sums
from local import M, support
from pressure_gap import HERE, read
from read_one import MENU, condition, observe, state
from read_one_precision import native
from read_one_study import write
from reply_unrounded import real_shares
from taper import MASKS, N, Independent, Plenum

TAILS = (1, 2)
METHODS = ('direct', 'full', 'common', 'separate', 'scalar')
QUERY = MENU[61]
MASK = np.asarray(MASKS)
GUARD = 1e-8
OLD = HERE.parent/'throughflow'/'development.json'


def top(v, k):
    return float(np.mean(np.sort(v)[-k:]))


def material_bounds(a):
    changed = a*MASK
    low = (1/changed.mean(axis=1)).mean(axis=1)
    high = 1/(1/(1/changed).mean(axis=2)).mean(axis=1)
    return low, high


def allocations(sub, x=None, words=None):
    """Omit the last weight of each simplex and all deterministic groups."""
    result = []
    offset = 0
    encoding = x is not None
    assert encoding != (words is not None)
    for q, cols in zip(sub['mass'],sub['columns'],strict=True):
        n = len(cols)
        if encoding:
            block = x[offset:offset+n]
            offset += n
            assert sum(block)==q*ALLOCATION and min(block)>=0
            if q:
                result.extend(block[:-1])
        else:
            size = n-1 if q else 0
            block = words[offset:offset+size] if q else [0]*(n-1)
            offset += size
            result.extend([*block,q*ALLOCATION-sum(block)])
    assert offset == len(x if encoding else words)
    return result


def dual_lower(sub,m,b,k,ref):
    w = [F(v, k*WEIGHT) for v in weights(ref['z'],k)]
    anchors = [F(n,POINT) for n in ref['t']]
    slopes = [2*v/(2-h)**2 for v,h in zip(w,anchors,strict=True)]
    offset = -sum(v*(h/(2-h))**2 for v,h in zip(w,anchors,strict=True))
    return max(0, floor(UNIT*(offset+support(m,b,slopes,sub['columns']))))


class Record:
    def __init__(self, p, field):
        row = state(field)
        self.sub = condition(row, QUERY, observe(field,row,QUERY))
        self.m, self.b = native(field, QUERY)
        self.p = p
        cols = self.sub['columns']
        possible = np.asarray([[j in c or j-1 in c for j in range(M)] for c in cols])
        forced = np.asarray([[all(j in (v,v+1) for v in c) for j in range(M)] for c in cols])
        mass, bg = np.asarray(self.m,float), np.asarray(self.b,float)
        self.member_lo = p/(1-.5*(bg+mass@forced))
        self.member_hi = p*(1+bg+mass@possible)
        self.width = sum(len(c)-1 for q,c in zip(self.sub['mass'],cols,strict=True) if q)

    def costs(self,x):
        hits = real_shares(self.sub,self.m,self.b,x)
        return tail_costs([v/2 for v in hits])[:2]

    def prepare(self, methods):
        program = Program(self.sub)
        primals, lowers = [], []
        for k in TAILS:
            ref, _ = program.solve(np.array([k]),None,32)
            primals.append(ref['x'])
            lowers.append(dual_lower(self.sub,self.m,self.b,k,ref))
        packets, residual = {}, {}
        if 'scalar' in methods:
            packets['scalar'] = pack('<d2Q',self.p,*lowers)
        if 'separate' in methods:
            words = []
            errors = []
            for j,x in enumerate(primals):
                error = ceil_units(self.costs(x)[j]-F(lowers[j],UNIT))
                assert error >= 0
                words.extend([*allocations(self.sub,x),error])
                errors.append(error)
            packets['separate'] = pack('<d'+'Q'*len(words),self.p,*words)
            residual['separate'] = errors
        if 'common' in methods:
            ref,_ = program.solve(np.array(TAILS),np.asarray(lowers)/UNIT,32)
            x = ref['x']
            error = max(ceil_units(v-F(l,UNIT)) for v,l in zip(self.costs(x),lowers,strict=True))
            assert error >= 0
            words = allocations(self.sub,x)+[error]
            packets['common'] = pack('<d'+'Q'*len(words),self.p,*words)
            residual['common'] = error
        return packets, residual, program.calls

    def decode(self, method, data):
        words = unpack('<d'+'Q'*((len(data)-8)//8),data)
        p, values = words[0],words[1:]
        assert self.p == p
        if method=='scalar':
            assert len(values)==2
            raw = [F(v,UNIT) for v in values]
        else:
            size = self.width+1
            assert len(values)==size*(2 if method=='separate' else 1)
            raw = []
            for offset in range(0,len(values),size):
                x = allocations(self.sub, words=values[offset:offset+self.width])
                costs = self.costs(x)
                take = [costs[offset//size]] if method=='separate' else costs
                raw.extend(v-F(values[offset+self.width],UNIT) for v in take)
        return np.array([p*(1+float(v)) for v in raw])


def verdict(lo, hi, lower, k):
    if max(lower,top(lo,k)) > 1+GUARD:
        return False
    if top(hi,k) <= 1-GUARD:
        return True
    return None


def decide(engine,a,k,method):
    lo, hi = material_bounds(a)
    result = verdict(lo,hi,0,k)
    lower = 0.
    nominals = lps = size = 0
    if result is None and method!='direct':
        p, field = nominal_field(engine,a)
        nominals = 1
        if method=='full':
            packet = pack('<d',p)+hit_sums(field).astype('<f8').tobytes()
            size = len(packet)
            decoded = np.frombuffer(packet,dtype='<f8')
            dl,dh = decoded[0]/(1-.5*decoded[1:]),decoded[0]*(1+decoded[1:])
        else:
            r = Record(p,field)
            packets,_,lps = r.prepare([method])
            size = len(packets[method])
            lower = r.decode(method,packets[method])[k-1]
            dl,dh = r.member_lo,r.member_hi
        lo,hi = np.maximum(lo,dl), np.minimum(hi,dh)
        result = verdict(lo,hi,lower,k)
    remaining = hi.copy()
    bought = []
    while result is None:
        j = int(np.argmax(remaining))
        assert remaining[j] != -np.inf
        value = engine.pressure(a*MASK[j])
        lo[j] = hi[j] = value
        remaining[j] = -np.inf
        bought.append(j)
        result = verdict(lo,hi,lower,k)
        if len(bought)==M and result is None:
            result = top(lo,k)<=1
    return dict(yes=bool(result),nominal=nominals,lps=lps,payload_bytes=size,bought=bought)


def bank_audit(bank,engine,independent):
    rows = []
    for _,tile,a in bank:
        lo,hi = material_bounds(a)
        p,field = nominal_field(engine,a)
        r = Record(p,field)
        start = perf_counter()
        packets,residual,lps = r.prepare(('common','separate','scalar'))
        prepared = perf_counter()-start
        bounds = {key:r.decode(key,value) for key,value in packets.items()}
        truth = np.asarray([independent.pressure(a*mask) for mask in MASK])
        fast = np.asarray([engine.pressure(a*mask) for mask in MASK])
        error = float(max(abs(fast-truth)))
        assert error < GUARD and abs(independent.pressure(a)-p)<GUARD
        assert all(np.max(v-truth)<GUARD for v in (lo,r.member_lo))
        assert all(np.max(truth-v)<GUARD for v in (hi,r.member_hi))
        member = [top(np.maximum(lo,r.member_lo),k) for k in TAILS]
        actual = [top(truth,k) for k in TAILS]
        assert max(abs(bounds['separate']-bounds['scalar'])) < GUARD
        assert max(bounds['common']-bounds['scalar']) < GUARD
        assert max(bounds['scalar']-actual) < GUARD
        rows.append(dict(tile=tile,p=p,truth=truth.tolist(),risk=actual,
                         common_member=member,material_lo=lo.tolist(),material_hi=hi.tolist(),
                         target_lower={k:v.tolist() for k,v in bounds.items()},
                         packets={k:v.hex() for k,v in packets.items()},lps=lps,
                         errors=residual,assembly_error=error,both_preparation_seconds=prepared))
    return rows


def run(out,smoke=False):
    start = process_time()
    engine, reference = Plenum(), Independent(N)
    geometry = {(r['core'],r['i']):r['hash'] for r in read(OLD)['rows']}
    rows = []
    rng = np.random.default_rng(81072)
    flows = lps = 0
    for core in ('berea','bei'):
        raw = volume(core)
        for i in range(16):
            # One exhaustive dual-assembly audit and at most ten complete searches.
            assert flows+16*(2+2*M+10*(M+1)) <= 170000 and lps+16*33 <= 32000
            base,meta = section(raw,core,i)
            assert meta['hash']==geometry[core,i]
            audit = bank_audit(proposals(base),engine,reference)
            paths = []
            for k in TAILS:
                for method in rng.permutation(METHODS).tolist():
                    wall = perf_counter()
                    a0,_ = section(raw,core,i)
                    path = []
                    for _,tile,a in proposals(a0):
                        record = decide(engine,a,k,method)
                        path.append(dict(tile=tile,**record))
                        if record['yes']:
                            break
                    elapsed = perf_counter()-wall
                    for step,valid in zip(path,audit):
                        assert step['tile']==valid['tile'] and step['yes']==(valid['risk'][k-1]<=1)
                    assert len(path)==16 or path[-1]['yes']
                    paths.append(dict(k=k,method=method,seconds=elapsed,path=path))
            rows.append(dict(core=core,index=i,geometry_sha256=meta['hash'],designs=audit,paths=paths))
            flows += len(audit)*(2+2*M)
            lps += sum(r['lps'] for r in audit)
            for path in paths:
                flows += sum(v['nominal']+len(v['bought']) for v in path['path'])
                lps += sum(v['lps'] for v in path['path'])
            elapsed = process_time()-start
            write(out,dict(rows=rows,cpu=elapsed,flows=flows,lps=lps))
            print(core,i,'CPU',round(elapsed,2),flush=True)
            assert elapsed<900
            if smoke:
                return


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.out,args.smoke)
