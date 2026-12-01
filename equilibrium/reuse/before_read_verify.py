"""Rational checker for archived reply witnesses and complete real-interval covers."""
from collections import Counter
from fractions import Fraction as F
import json
from time import process_time

from absolute import shares, tail_costs
from compromise_verify import Q, WEIGHT
from continuum import ceil_units, concave_slopes
from local import M, support
from pressure_gap import read
from read_one import LIMIT, MENU, condition, policies, transport
from read_one_precision import exact_price
from read_one_study import LOCK
from before_read import PUBLIC, PROOF


def allocation_point(row, coarse, location, s, optimized):
    sub = condition(row,location,s)
    alloc = (optimized or coarse)['joint']['x']
    if optimized is None:
        alloc = transport(alloc,location,sub['mass'][location[0]])
    risk = tail_costs(shares(sub,alloc))
    return sub, risk, (optimized or coarse)['individual']


def verify_segment(nodes):
    # Partial summation in slope differences, independently of the optimizer's
    # affine-increment calculation. The tangent may be selected per tail.
    excesses = [[] for _ in range(M)]
    for side,(_,_,individual) in enumerate(nodes):
        lower = []
        for row,_,_ in nodes:
            prefix = []
            for k,dual in enumerate(individual,1):
                z = dual['z']
                assert sum(z) == k*WEIGHT and min(z) >= 0 and max(z) <= WEIGHT
                prefix.append(F(support(row['mass'],row['background'],z,row['columns']),Q*WEIGHT))
            lower.append(prefix)
        profile = concave_slopes(lower[side])
        slopes = [1/(1-t)**2 for t in profile]
        offset = F(0)
        weighted = [F(0),F(0)]
        for j,(v,w) in enumerate(zip(profile,slopes,strict=True)):
            offset -= v*v*w
            for i in range(2):
                if j:
                    weighted[i] += (slopes[j-1]-w)*lower[i][j-1]
            affine = [(offset+weighted[i]+w*lower[i][j])/(j+1) for i in range(2)]
            excesses[j].append(max(nodes[i][1][j]-affine[i] for i in range(2)))
    return max(0,ceil_units(max(map(min,excesses))))


def verify():
    start = process_time()
    rows = read(PUBLIC.name)
    proof = read(PROOF.name)
    fixed = json.loads(LOCK.read_text())['location']
    counts = Counter()
    for item,result in zip(rows,proof,strict=True):
        assert all(result[k]==item[k] for k in ('panel','source','index'))
        row, cert = item['row'], item['coarse']
        assert policies(row,cert['joint'])['priced'] == result['priced'] and fixed == result['fixed']
        assert set(result['locations']) == {str(i) for i in range(len(MENU))}
        for idx,out in result['locations'].items():
            loc = MENU[int(idx)]
            q = row['mass'][loc[0]]
            counts[out['status']] += 1
            if out['status'] == 'fail':
                s = out['reply']
                sub = condition(row,loc,s)
                assert 0 <= s <= q and out['lower'] > LIMIT
                m,b = [[F(x,Q) for x in sub[k]] for k in ('mass','background')]
                candidates = [(cert,loc)] if out['ref'] is None else [(out['ref'],None),(cert,loc)]
                assert any(exact_price(sub,m,b,c,query,extra=out.get('extra') if query is None else None)[0]
                           >= out['lower'] for c,query in candidates)
            elif out['status'] == 'pass':
                intervals = out['intervals']
                assert intervals[0][0] == 0 and intervals[-1][1] == q
                points = {int(s):allocation_point(row,cert,loc,int(s),opt) for s,opt in out['refs'].items()}
                for i,(lo,hi,cap) in enumerate(intervals):
                    assert lo <= hi and cap <= LIMIT and (i == 0 or intervals[i-1][1] == lo)
                    assert verify_segment((points[lo],points[hi])) == cap
            else:
                assert out['status'] == 'unresolved'
    assert len(rows) == 33 and sum(counts.values()) == 33*62
    print(dict(counts),'verified without an LP in',round(process_time()-start,2),'CPU seconds')


if __name__ == '__main__':
    verify()
