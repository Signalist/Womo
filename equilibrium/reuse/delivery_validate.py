"""Qualify the physical designs against the continuous fixed-flow ceiling."""
import argparse
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from delivery_pump import MASK, METHODS, TAILS, N, Plenum, decide, proposals, section, volume
from enclose import energy_at_unit_head, endpoints
from pressure_gap import HERE, read
from read_one_study import write


def material_codes(a, pixels):
    den = 20*pixels
    codes = np.rint(MASK*a*den).astype(int)
    np.testing.assert_allclose(codes/den,MASK*a,atol=1e-14,rtol=0)
    return codes,den


def qualify(a,pixels,solvers,ks=TAILS,coarse=None):
    codes,den = material_codes(a,pixels)
    lower = [F(0)]*len(MASK)
    upper = [None]*len(MASK)
    calls = 0
    if coarse is not None:
        for j in np.argsort(coarse)[-max(ks):]:
            lower[j] = 1/energy_at_unit_head(solvers[1],codes[j],den,False)
            calls += 1
    history = []
    for factor in [0,1,2,4]:
        if factor:
            for j,code in enumerate(codes):
                lo,hi = endpoints(solvers[factor],code,den,factor)
                lower[j] = max(lower[j],lo)
                upper[j] = min(hi,upper[j]) if upper[j] is not None else hi
                assert lower[j]<=upper[j]
            calls += 2*len(codes)
        table = []
        for k in ks:
            lo = sum(sorted(lower)[-k:])/k
            hi = None if any(v is None for v in upper) else sum(sorted(upper)[-k:])/k
            decision = False if lo>1 else True if hi is not None and hi<=1 else None
            table.append(dict(k=k,yes=decision,lower=[lo.numerator,lo.denominator],
                              upper=[hi.numerator,hi.denominator] if hi is not None else None))
        if factor or coarse is not None:
            history.append(dict(grid=N*max(1,factor),full_catalogue=bool(factor),targets=table))
        if all(d['yes'] is not None for d in table):
            break
    return history,calls


def run(path):
    start=process_time()
    data=read('delivery-pump.json.gz')
    assert len(data['rows'])==32
    solvers={f:Plenum(N*f) for f in [1,2,4]}
    rng=np.random.default_rng(81072)
    engine=solvers[1]
    rows=[]
    calls=lps=0
    raw={c:volume(c) for c in ('berea','bei')}
    for rec in data['rows']:
        core,i=rec['core'],rec['index']
        pixels=4 if core=='berea' else 9
        base,meta=section(raw[core],core,i)
        assert meta['hash']==rec['geometry_sha256']
        controls=[]
        expected={k:None for k in TAILS}
        unresolved={k:[] for k in TAILS}
        for (_,tile,a),d in zip(proposals(base),rec['designs'],strict=True):
            assert d['tile']==tile
            history,n=qualify(a,pixels,solvers,coarse=d['truth'])
            calls+=n
            for item in history[-1]['targets']:
                k=item['k']
                if item['yes'] is None and expected[k] is None:
                    unresolved[k].append(tile)
                assert not item['yes'] or d['risk'][k-1]<=1
                if item['yes'] and expected[k] is None:
                    expected[k]=tile
            controls.append(dict(tile=tile,calls=n,history=history))
        paths=[]
        for k in TAILS:
            for method in rng.permutation(METHODS).tolist():
                wall=perf_counter()
                a0,_=section(raw[core],core,i)
                steps=[]
                accepted=None
                unknown=[]
                for _,tile,a in proposals(a0):
                    step=decide(engine,a,k,method)
                    calls+=step['nominal']+len(step['bought'])
                    lps+=step['lps']
                    step.update(tile=tile,validation_calls=0)
                    if step['yes']:
                        history,n=qualify(a,pixels,solvers,ks=[k])
                        final=history[-1]['targets'][0]['yes']
                        if final is None:
                            unknown.append(tile)
                        step.update(continuous=final,validation_calls=n)
                        calls+=n
                        if final:
                            accepted=tile
                    steps.append(step)
                    if accepted is not None:
                        break
                elapsed=perf_counter()-wall
                assert accepted==expected[k]
                assert unknown==unresolved[k]
                paths.append(dict(k=k,method=method,returned=accepted,
                                  unresolved_before_return=unknown,path=steps,seconds=elapsed))
        rows.append(dict(core=core,index=i,designs=controls,paths=paths))
        elapsed=process_time()-start
        assert calls+data['flows']<170000 and lps+data['lps']<32000 and elapsed+data['cpu']<900
        write(path,dict(rows=rows,flows=calls,lps=lps,cpu=elapsed))
        print(core,i,'CPU',round(elapsed,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'delivery-validation.json.gz')
    run(p.parse_args().out)
