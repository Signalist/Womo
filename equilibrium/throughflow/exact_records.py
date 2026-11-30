"""Find and check common primal and per-tail dual rational witnesses."""
import argparse
import json
from fractions import Fraction
from math import lcm

import numpy as np

from overlap_records import HERE, N, M, Q, COLUMNS, optimize, verify_gap

def reconstruct(values):
    fractions = [Fraction(float(v)).limit_denominator(4096) for v in values]
    denom = lcm(*(v.denominator for v in fractions))
    return dict(denominator=denom,numerators=[int(v*denom) for v in fractions])


def certifies(mass, common, duals):
    # Incidence and group sums are checked directly, without LP matrices or floats.
    if len(common['numerators'])!=sum(map(len,COLUMNS)) or len(duals)!=N:
        return False
    den = common['denominator']
    loads = [0]*M
    offset = 0
    for q, cols in zip(mass,COLUMNS,strict=True):
        weights = common['numerators'][offset:offset+len(cols)]
        if min(weights)<0 or sum(weights)!=q*den:
            return False
        for col,weight in zip(cols,weights,strict=True):
            loads[col] += weight
            loads[col+1] += weight
        offset += len(cols)
    sorted_load = sorted(loads,reverse=True)
    for k,certificate in enumerate(duals,1):
        d = certificate['denominator']
        z = certificate['numerators']
        if len(z)!=M or min(z)<0 or max(z)>d or sum(z)!=k*d:
            return False
        support = sum(q*min(z[j]+z[j+1] for j in cols) for q,cols in zip(mass,COLUMNS,strict=True))
        if d*sum(sorted_load[:k])!=den*support:
            return False
    return True


def verify():
    base = json.loads((HERE/'overlap-records.json').read_text())
    result = json.loads((HERE/'exact-records.json').read_text())
    counts = {'parity':0,'common':0,'no':0,'unresolved':0}
    for row,r in zip(base['rows'],result,strict=True):
        assert (row['core'],row['i'])==(r['core'],r['i'])
        mass = row['mass']
        assert len(mass)==len(COLUMNS) and min(mass)>=0 and sum(mass)==Q
        if row['outcome']=='yes':
            group = np.split(row['parity_assignment'],np.cumsum(list(map(len,COLUMNS)))[:-1])
            load = np.zeros(M,dtype=np.int64)
            for q,cols,weights in zip(mass,COLUMNS,group,strict=True):
                assert sum(weights)==16*17*q and min(weights)>=0
                load[cols]+=weights
                load[cols+1]+=weights
            assert np.array_equal(load,Q*np.where(np.arange(M)%2==0,16,17))
            assert r['method']=='parity'
        else:
            gap = verify_gap(np.array(mass),np.array(row['allocations']),np.array(row['dual']))
            assert gap==row['gap_numerator']
            if r['method']=='common':
                assert certifies(mass,r['common'],r['duals'])
            elif r['method']=='no':
                assert gap>0
            else:
                assert r['method']=='unresolved' and gap<=0
        counts[r['method']]+=1
    print('Exact per-record certificates',counts)


def main():
    base = json.loads((HERE/'overlap-records.json').read_text())
    output=[]
    for row in base['rows']:
        result = dict(core=row['core'],i=row['i'])
        if row['outcome']=='unresolved':
            m = np.array(row['mass'])
            common = reconstruct(Q*optimize(m,list(range(1,M)))[0])
            duals = [reconstruct(optimize(m,[k])[1][0]) for k in range(1,M)]
            if certifies(row['mass'],common,duals):
                result.update(method='common',common=common,duals=duals)
            else:
                result.update(method='unresolved')
        else:
            result.update(method='parity' if row['outcome']=='yes' else 'no')
        output.append(result)
    (HERE/'exact-records.json').write_text(json.dumps(output,separators=(',',':'))+'\n')
    verify()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    if parser.parse_args().verify:
        verify()
    else:
        main()
