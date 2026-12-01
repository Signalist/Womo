"""One exact common-tail certificate, versus individual tail programs."""
import argparse
import json
import random
from fractions import Fraction
from time import perf_counter

import numpy as np

from conflict import HERE
from overlap_records import N, M, Q, COLUMNS, balanced_parities, optimize, program_matrices
from exact_records import reconstruct

# Tuples of Python indices keep all certificate arithmetic in unbounded integers.
COLS = [tuple(map(int,cols)) for cols in COLUMNS]
TAILS = tuple(range(1,M))


def loads(mass,background,allocation,columns=COLS):
    den,weights=allocation['denominator'],allocation['numerators']
    if den<=0 or len(weights)!=sum(map(len,columns)) or min(weights)<0:
        raise ValueError('invalid allocation')
    result=[v*den for v in background]
    offset=0
    for q,cols in zip(mass,columns,strict=True):
        local=weights[offset:offset+len(cols)]
        if sum(local)!=q*den:
            raise ValueError('wrong regional mass')
        for j,w in zip(cols,local):
            result[j]+=w
            result[j+1]+=w
        offset+=len(cols)
    return result


def support(mass,background,weights,columns=COLS):
    fixed=sum(a*b for a,b in zip(background,weights,strict=True))
    return fixed+sum(q*min(weights[i]+weights[i+1] for i in cols)
                     for q,cols in zip(mass,columns,strict=True))


def violated_cut(mass,background,y,den):
    for level in sorted(set(y),reverse=True):
        # This includes the full set if the total had been allowed to vary.
        mask=[int(v>=level) for v in y]
        if sum(v*s for v,s in zip(y,mask))!=den*support(mass,background,mask):
            return mask
    return None


def aggregate_optimal(mass,background,y,allocation,gradient):
    w=gradient['numerators']
    d=gradient['denominator']
    if len(w)!=M or d<=0:
        return False
    # Convex hull of permutations of (M-1,...,0); its support is sum_{k<M} T_k.
    partial=np.cumsum(np.array(sorted(w,reverse=True),dtype=object))
    ceiling=np.cumsum(np.array(range(M-1,-1,-1),dtype=object))*d
    if any(partial>ceiling) or partial[-1]!=ceiling[-1]:
        return False
    objective=sum(v*i for v,i in zip(sorted(y),range(M)))
    return objective*d==allocation['denominator']*support(mass,background,w)


def validate(mass,background,record):
    allocation=record['allocation']
    den=allocation['denominator']
    y=loads(mass,background,allocation)
    if record['decision']=='yes':
        if 'tail_duals' not in record:
            return violated_cut(mass,background,y,den) is None
        for k,z in zip(TAILS,record['tail_duals'],strict=True):
            weights,d=z['numerators'],z['denominator']
            if len(weights)!=M or d<=0 or min(weights)<0 or max(weights)>d or sum(weights)!=k*d:
                return False
            if sum(sorted(y,reverse=True)[:k])*d!=den*support(mass,background,weights):
                return False
        return True
    if not aggregate_optimal(mass,background,y,allocation,record['gradient']):
        return False
    if 'tail_allocations' in record:
        summed=Fraction()
        for k,alt in zip(TAILS,record['tail_allocations'],strict=True):
            value=sum(sorted(loads(mass,background,alt),reverse=True)[:k])
            summed+=Fraction(value,alt['denominator'])
        return summed < Fraction(sum(v*i for v,i in zip(sorted(y),range(M))),den)
    mask=record['violated_cut']
    return mask==violated_cut(mass,background,y,den) and mask is not None


def select(mass,background,method):
    m=np.array(mass)
    b=np.array(background)
    if not any(b) and sum(mass)==Q:
        fast=balanced_parities(m)
        if fast is not None:
            return dict(decision='yes',allocation=dict(denominator=272,numerators=fast)),0
    p,z=optimize(m,TAILS,b)
    allocation=reconstruct(p*Q)
    y=loads(mass,background,allocation)
    cut=violated_cut(mass,background,y,allocation['denominator'])
    result=dict(decision='yes' if cut is None else 'no',allocation=allocation)
    if cut is not None:
        result['gradient']=reconstruct(z.sum(axis=0))
    if method=='local':
        if cut is not None:
            result['violated_cut']=cut
        return result,1
    # Independently decide whether candidate tail sums attain the individual minima.
    solutions=[optimize(m,[k],b) for k in TAILS]
    targets=[reconstruct(s[1][0]) for s in solutions]
    is_common=all(sum(sorted(y,reverse=True)[:k])*s['denominator']==
                  allocation['denominator']*support(mass,background,s['numerators'])
                  for k,s in zip(TAILS,targets))
    result['decision']='yes' if is_common else 'no'
    if is_common:
        result['tail_duals']=targets
    else:
        result['gradient']=reconstruct(z.sum(axis=0))
        result['tail_allocations']=[reconstruct(s[0]*Q) for s in solutions]
    return result,1+N


def cases():
    base=json.loads((HERE.parent/'throughflow/overlap-records.json').read_text())['rows']
    stress=json.loads((HERE/'conflict.json').read_text())['rows']
    for r,c in zip(base,stress,strict=True):
        assert (r['core'],r['i'])==(c['core'],c['i'])
        for shifted in (False,True):
            b=[0]*M
            if shifted:
                b[1:4]=[c['high'],c['middle'],c['middle']]
            yield r['core'],r['i'],shifted,r['mass'],b


def run():
    rng=random.Random(273301)
    start=perf_counter()
    program_matrices(1)
    program_matrices(N)
    setup=perf_counter()-start
    records=[]
    for core,i,shift,mass,b in cases():
        outputs={}
        for rep in range(3):
            methods=['local','individual']
            rng.shuffle(methods)
            for method in methods:
                started=perf_counter()
                cert,calls=select(mass,b,method)
                valid=validate(mass,b,cert)
                elapsed=perf_counter()-started
                if not valid:
                    cert={'decision':'unresolved'}
                if rep==0:
                    outputs[method]=dict(certificate=cert,lp_calls=calls,seconds=[],bytes=len(
                        json.dumps(cert,separators=(',',':')).encode()))
                assert outputs[method]['certificate']==cert
                outputs[method]['seconds'].append(elapsed)
        records.append(dict(core=core,i=i,shifted=shift,methods=outputs))
    path=HERE/'local.json'
    path.write_text(json.dumps(dict(setup_s=setup,rows=records),separators=(',',':'))+'\n')


def verify():
    rows=json.loads((HERE/'local.json').read_text())['rows']
    for case,row in zip(cases(),rows,strict=True):
        core,i,shift,mass,b=case
        assert (core,i,shift)==(row['core'],row['i'],row['shifted'])
        for inp in row['methods'].values():
            cert=inp['certificate']
            assert validate(mass,b,cert) and cert['decision']==('no' if shift else 'yes')
            assert inp['bytes']==len(json.dumps(cert,separators=(',',':')).encode())
    print(len(rows),'public records, two distinct policies, every decision verified with integer arithmetic.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    if not parser.parse_args().verify:
        run()
    verify()
