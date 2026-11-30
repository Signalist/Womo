"""Probe reuse with single-hit energy released by the same connected Darcy field."""
import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import json
from time import process_time

import numpy as np
from scipy.sparse.linalg import spsolve
from skfem import asm

from conflict import HERE
from local import COLS, M, N, Q, loads, select, support, validate
from overlap_records import integer_vector
from physics import Independent, Plenum, darcy
from strip_model import GROUP

rows_y,cols_x=np.indices((N,N))
TOP=rows_y<N//2
MASKS=[np.where((cols_x==j)|(TOP&(cols_x+1==j)),.5,1.) for j in range(M)]
assert np.array_equal(np.sum(np.array(MASKS)==.5,axis=0),1+TOP)


def specimen(info,raw,i):
    n=info['shape_zyx'][0]
    block=max(1,int(np.floor(342/(N*info['pitch_um'])+.5)))
    side=N*block
    z=int((i+.5)*n/16)
    y=min(n-side,max(0,int(np.floor(((i//4)+.5)*n/4-side/2))))
    x=min(n-side,max(0,int(np.floor(((i%4)+.5)*n/4-side/2))))
    pixels=raw[z,y:y+side,x:x+side]
    material=.7+1.8*(pixels==info['pore']).reshape(N,block,N,block).mean(axis=(1,3))
    return material,dict(zyx=[z,y,x],block=block,hash=hashlib.sha256(pixels.tobytes()).hexdigest())


def release(energy):
    regional=np.bincount(GROUP,weights=(energy*TOP).ravel(),minlength=len(COLS))
    known=np.r_[energy[~TOP].reshape(-1,N).sum(axis=0),0.]
    return np.r_[regional,known]


def reference_field(engine,material):
    a=material.ravel()[engine.cell]
    matrix=asm(darcy.diffusion,engine.basis,k=a[:,None])
    p=engine.left.astype(float)
    p[engine.free]=spsolve(matrix[engine.free][:,engine.free],-(matrix@p)[engine.free])
    reaction=matrix@p
    flow=reaction[engine.left].sum()
    assert abs(flow+reaction[engine.right].sum())<1e-10
    gradient=engine.basis.interpolate(p).grad
    en=a*(np.square(gradient).sum(axis=0)*engine.basis.dx).sum(axis=1)/flow
    field=np.empty(N*N)
    field[engine.cell]=en
    return 1/flow,field.reshape(N,N)


def diagnose(mass,b,cert):
    den=cert['allocation']['denominator']
    y=[F(v,den*Q) for v in loads(mass,b,cert['allocation'])]
    score=[1/(1-v/2) for v in y]
    order=sorted(range(M),key=lambda j:y[j],reverse=True)
    sorted_scores=[score[j] for j in order]
    best_lower=F(0)
    max_upper=F(0)
    bounds=[]
    saved=cert['allocation']['numerators']
    for k in range(1,M+1):
        v=sum(sorted_scores[:k])/k
        if cert['decision']=='yes':
            bounds.append(float(v))
            continue
        threshold=y[order[k-1]]
        above=sum(x>threshold for x in y)
        equal=y.count(threshold)
        g=[s*s*F(1,2*k)*(1 if x>threshold else F(k-above,equal) if x==threshold else 0)
           for x,s in zip(y,score)]
        gap=sum(t*x for t,x in zip(g,y))-support(mass,b,g)/Q
        assert gap>=0
        max_upper=max(max_upper,gap)
        bounds.append(float(v-gap))
        if k==M or y[order[k]]==threshold or gap==0:
            continue
        offset=0
        for cols in COLS:
            cheapest=min(cols,key=lambda j:g[j]+g[j+1])
            for pos,j in enumerate(cols):
                if not saved[offset+pos] or g[cheapest]+g[cheapest+1]>=g[j]+g[j+1]:
                    continue
                step=min(F(saved[offset+pos],den*Q),(threshold-y[order[k]])/3)
                alt=y.copy()
                for q in (j,j+1):
                    alt[q]-=step
                for q in (cheapest,cheapest+1):
                    alt[q]+=step
                actual=sum(sorted((1/(1-z/2) for z in alt),reverse=True)[:k])/k
                best_lower=max(best_lower,v-actual)
            offset+=len(cols)
    assert best_lower<=max_upper
    return dict(lower=str(best_lower),upper=str(max_upper),lower_risk=bounds)


def main():
    start=process_time()
    solver,reference=Plenum(),Independent(N)
    source=HERE.parent/'multirock'
    cache=HERE.parents[1]/'.cache/multirock'
    rows=[]
    for info in json.loads((source/'images.json').read_text()):
        path=cache/(info['id']+'.raw')
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==info['raw_sha256']
        raw=np.memmap(path,mode='r',dtype='u1',shape=tuple(info['shape_zyx']))
        for i in range(16):
            if process_time()-start>207:
                rows.append(dict(rock=info['id'],i=i,reason='CPU cap'))
                continue
            a,where=specimen(info,raw,i)
            nominal,en=solver.solve(a)
            independent,field=reference_field(reference,a)
            assert abs(independent-nominal)<1e-10
            fractions=release(en.reshape(N,N)/nominal)
            reference_fractions=release(field)
            assert abs(fractions-reference_fractions).max()<1e-11
            digital=integer_vector(fractions,Q)
            assert np.array_equal(digital,integer_vector(reference_fractions,Q))
            mass,b=digital[:len(COLS)].tolist(),digital[len(COLS):].tolist()
            error=float(abs(digital/Q-reference_fractions).sum())
            truth=[reference.pressure(a*m)/independent for m in MASKS]
            actual=[solver.pressure(a*m)/nominal for m in MASKS]
            assert np.max(abs(np.array(actual)-truth))<1e-10
            arms={}
            for name,background in [('full',b),('upper_only',[0]*M)]:
                try:
                    cert,calls=select(mass,background,'local')
                    if not validate(mass,background,cert):
                        raise ValueError('could not certify exact rational output')
                except (ValueError,ArithmeticError) as exc:
                    arms[name]=dict(decision='unresolved',reason=str(exc))
                    continue
                arms[name]=cert
            diagnostic=None
            if arms['full']['decision']!='unresolved':
                diagnostic=diagnose(mass,b,arms['full'])
                truths=np.cumsum(sorted(truth,reverse=True))/np.arange(1,M+1)
                assert np.all(np.array(diagnostic['lower_risk'])<=truths+2*error+1e-10)
            rows.append(dict(rock=info['id'],i=i,**where,scale=nominal,mass=mass,background=b,
                             rounding_l1=error,truth=truth,arms=arms,diagnostic=diagnostic))
        print(info['id'],Counter(r['arms']['full']['decision'] for r in rows if r['rock']==info['id'] and 'arms' in r),flush=True)
    out=dict(cpu_s=process_time()-start,rows=rows)
    (HERE/'taper.json').write_text(json.dumps(out,separators=(',',':'))+'\n')


def verify():
    rows=json.loads((HERE/'taper.json').read_text())['rows']
    assert len({(r['rock'],r['i']) for r in rows})==144
    for r in rows:
        if 'arms' not in r:
            assert r['reason']=='CPU cap'
            continue
        mass,b=r['mass'],r['background']
        assert sum(mass)+sum(b)==Q
        for arm,background in [('full',b),('upper_only',[0]*M)]:
            cert=r['arms'][arm]
            if cert['decision']!='unresolved':
                assert validate(mass,background,cert)
        if r['diagnostic'] is not None:
            assert r['diagnostic']==diagnose(mass,b,r['arms']['full'])
    print(Counter((r['arms']['upper_only']['decision'],r['arms']['full']['decision']) for r in rows if 'arms' in r))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    if p.parse_args().verify:
        verify()
    else:
        main()
