"""Independent-tail control with sorted breakpoints, early exit and compact evidence."""
from collections import Counter
from fractions import Fraction
import argparse
import json
import random
from time import perf_counter

import numpy as np

from local import (HERE, N, M, Q, TAILS, aggregate_optimal, balanced_parities, cases, loads,
                   optimize, program_matrices, reconstruct, select, support, validate)


def points(y):
    ordered=sorted(y,reverse=True)
    return [k for k in TAILS if ordered[k-1]!=ordered[k]]


def baseline(mass,b):
    m=np.array(mass)
    if not any(b):
        fast=balanced_parities(m)
        if fast is not None:
            return dict(decision='yes',allocation=dict(denominator=272,numerators=fast)),0
    p,z=optimize(m,TAILS,np.array(b))
    allocation=reconstruct(p*Q)
    y=loads(mass,b,allocation)
    proof=[]
    for k in points(y):
        q,dual=optimize(m,[k],np.array(b))
        alternative=reconstruct(q*Q)
        other=loads(mass,b,alternative)
        if sum(sorted(other,reverse=True)[:k])*allocation['denominator']<sum(sorted(y,reverse=True)[:k])*alternative['denominator']:
            return dict(decision='no',allocation=allocation,gradient=reconstruct(z.sum(axis=0)),
                        tail=k,alternative=alternative),2+len(proof)
        proof.append(reconstruct(dual[0]))
    return dict(decision='yes',allocation=allocation,breakpoint_duals=proof),1+len(proof)


def check(mass,b,cert):
    allocation=cert['allocation']
    y=loads(mass,b,allocation)
    den=allocation['denominator']
    if cert['decision']=='yes':
        if 'breakpoint_duals' not in cert:
            return validate(mass,b,cert)
        for k,s in zip(points(y),cert['breakpoint_duals'],strict=True):
            v,d=s['numerators'],s['denominator']
            if d<=0 or len(v)!=M or min(v)<0 or max(v)>d or sum(v)!=k*d:
                return False
            if sum(sorted(y,reverse=True)[:k])*d!=support(mass,b,v)*den:
                return False
        return True
    k=cert['tail']
    alt=cert['alternative']
    a=loads(mass,b,alt)
    return (k in points(y) and aggregate_optimal(mass,b,y,allocation,cert['gradient']) and
            sum(sorted(a,reverse=True)[:k])*den<sum(sorted(y,reverse=True)[:k])*alt['denominator'])


def main():
    rng=random.Random(2580417)
    program_matrices(1)
    program_matrices(N)
    rows=[]
    for core,i,shift,mass,b in cases():
        arms={}
        for rep in range(3):
            order=['breakpoint','local']
            rng.shuffle(order)
            for arm in order:
                start=perf_counter()
                cert,n=baseline(mass,b) if arm=='breakpoint' else select(mass,b,'local')
                verifying=perf_counter()
                assert (check if arm=='breakpoint' else validate)(mass,b,cert)
                end=perf_counter()
                if rep==0:
                    arms[arm]=dict(certificate=cert,lp=n,time=[],verify=[],
                                   bytes=len(json.dumps(cert,separators=(',',':')).encode()))
                assert cert==arms[arm]['certificate']
                arms[arm]['time'].append(end-start)
                arms[arm]['verify'].append(end-verifying)
        rows.append(dict(core=core,i=i,shifted=shift,arms=arms))
    (HERE/'breakpoints.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')


def verify():
    rows=json.loads((HERE/'breakpoints.json').read_text())
    counts=Counter()
    for row,(c,i,shift,mass,b) in zip(rows,cases(),strict=True):
        assert (c,i,shift)==(row['core'],row['i'],row['shifted'])
        for arm,data in row['arms'].items():
            cert=data['certificate']
            assert (check if arm=='breakpoint' else validate)(mass,b,cert)
            assert cert['decision']==('no' if shift else 'yes')
            counts[arm,cert['decision']]+=1
    print(counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    if not parser.parse_args().verify:
        main()
    verify()
