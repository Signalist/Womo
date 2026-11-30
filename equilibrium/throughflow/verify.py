"""Verify all archived decisions, continuum classifications, and selected rational trials."""
import json
from collections import Counter
from fractions import Fraction

import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import asm

from development import METHODS, proposals, section
from physics import HERE, N, Independent, darcy, smoke
from service import volume
from strip_model import MAPS, tail

def exact_trial(engine, codes, denom, dual):
    # Independent Q1 assembly with non-collapsed boundary nodes and imposed unit head.
    material = denom/codes if dual else codes/denom
    K = asm(darcy.diffusion,engine.basis,k=material.ravel()[engine.cell,None])
    p = engine.left.astype(float)
    p[engine.free] = spsolve(K[engine.free][:,engine.free],-(K@p)[engine.free])
    n = len(codes)
    x,y = np.rint(n*engine.basis.doflocs).astype(int)
    v = np.zeros_like(codes,shape=(n+1,n+1),dtype=np.int64)
    v[y,x] = np.rint(p * (1<<20)).astype(np.int64)
    assert np.all(v[:,0]==1<<20) and np.all(v[:,-1]==0)
    # v(x,y)=v00 + b*x + c*y + d*x*y on a reference element.
    b = v[:-1,1:] - v[:-1,:-1]
    c = v[1:,:-1] - v[:-1,:-1]
    d = v[1:,1:] - v[1:,:-1] - b
    integrand = 3*(b*b+c*c+d*(b+c))+2*d*d
    energy = Fraction()
    for code in np.unique(codes):
        k = Fraction(int(code),denom)
        weight = 1/k if dual else k
        energy += weight * int(integrand[codes==code].sum())
    return energy/(3*(1<<40))


def main():
    smoke()
    data = json.loads((HERE/'development.json').read_text())
    enclosure = json.loads((HERE/'enclosures.json').read_text())
    raw = {name:volume(name) for name in ('berea','bei')}
    online = {m:dict(solves=0,search_s=0.,verification_s=0.) for m in METHODS}
    verdicts,meshes = Counter(),Counter()
    saved = calls = visited = triaged = certified_problems = coarse_returns = false_accept = 0
    checked = 0
    independent = {n:Independent(n) for n in (32,64,128)}
    for r,e in zip(data['rows'],enclosure['rows'],strict=True):
        assert (r['core'],r['i'])==(e['core'],e['i'])
        base,meta = section(raw[r['core']],r['core'],r['i'])
        assert meta['hash']==r['hash']
        bank = proposals(base)
        assert r['order']==[tile for _,tile,_ in bank]==[a['tile'] for a in e['bank']]
        expected = [a['tile'] for a in e['bank'] if a['verdict']]
        certified_problems += bool(expected)
        coarse = [tile for tile in r['order'] if tail(r['truth'][str(tile)][1:])<=1.]
        coarse_returns += bool(coarse)
        verify_tile = coarse[0] if coarse else None
        for candidate,(_,tile,a) in zip(e['bank'],bank,strict=True):
            low,high = None,None
            for record in candidate['bounds']:
                lo,hi = Fraction(*record['lo']),Fraction(*record['hi'])
                assert 0<lo<=hi and (low is None or low<=lo<=hi<=high)
                if record['n']==32:
                    assert abs(float(lo)-tail(r['truth'][str(tile)][1:]))<1e-7
                low,high = lo,hi
            assert candidate['verdict'] is (True if high<=1 else False if low>1 else None)
            verdicts[candidate['verdict']]+=1
            meshes[record['n']]+=1
            false_accept += int(tile in coarse and candidate['verdict'] is False)
            if tile==verify_tile:
                assert tail(r['fine']) <= float(high)+1e-9
            # Recover the near-pump failure interval with different nodal solves and polynomial integration.
            if r['core']=='berea' and r['i']==0 and tile==2:
                n=record['n']
                factor=n//N
                codes=np.rint(a*40).astype(int)
                bounds=[]
                for j in range(N):
                    w=20*codes
                    w[:,j]=7*codes[:,j]
                    w=w.repeat(factor,0).repeat(factor,1)
                    l=1/exact_trial(independent[n],w,800,False)
                    h=exact_trial(independent[n],w.T,800,True)
                    bounds.append((l,h))
                alt_lo=sum(sorted(v[0] for v in bounds)[-8:])/8
                alt_hi=sum(sorted(v[1] for v in bounds)[-8:])/8
                assert alt_lo==low and alt_hi==high
                checked+=64
        for method, arm in r['arms'].items():
            out=online[method]
            out['search_s']+=arm['search_s']
            out['verification_s']+=arm['verify_s']
            assert arm['tile']==verify_tile
            ids=[p['tile'] for p in arm['visited']]
            expected_ids = r['order'][:r['order'].index(verify_tile)+1] if coarse else r['order']
            assert ids == expected_ids
            for p in arm['visited']:
                scores=r['truth'][str(p['tile'])]
                risk=tail(scores[1:])
                assert (risk<=1.)==p['yes'] and p['pre'][0]<=risk<=p['pre'][1]
                for (source,lo,hi),cost,s in zip(p['path'],p['solve_s'],p['score'],strict=True):
                    assert cost>0 and abs(s-scores[source+1])<1e-10 and lo-1e-11<=risk<=hi+1e-11
                out['solves']+=len(p['path'])
        for cheap,exact in zip(r['arms']['regional']['visited'],r['arms']['ordered']['visited'],strict=True):
            a=[v[0] for v in cheap['path']]
            b=[v[0] for v in exact['path']]
            assert b==a[:len(b)]
            saved+=len(a)-len(b)
            visited+=1
            triaged+=int(not b and (cheap['pre'][0]>1 or cheap['pre'][1]<=1))
        calls+=r['dp_calls']
    assert len(data['rows'])==32 and sum(verdicts.values())==512
    print('Development',visited,'visited;',triaged,'material returns;',calls,'coverage calls;',saved,'saved solves')
    print('Independent searches',online)
    print('Exact continuum classifications',verdicts,'levels',meshes,'coarse/final successes',
          coarse_returns,certified_problems,'false candidate acceptances',false_accept)
    print(checked,'independently solved, exactly integrated trials reproduced the near-limit interval.')
    assert checked==64


if __name__=='__main__':
    main()
