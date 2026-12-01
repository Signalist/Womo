"""Frozen SPE10 layer experiment; pressure ratios are dimensionless at fixed total flow."""
import argparse
import gzip
import hashlib
import io
import json
from time import process_time
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.sparse.linalg import spsolve
from skfem import asm

from compromise import solve_record
from compromise_affine import solve as affine_solve, evaluate as affine_evaluate
from compromise_verify import HERE, Q, UNIT, allocation, bound_record
from continuum import summarize, curve, F
from local import select, validate
from taper import MASKS, Independent, Plenum, darcy, integer_vector, release

URL = 'https://www.sintef.no/contentassets/124f261f170947a6bc51dd76aea66129/SPE10.zip'
DIGEST = 'f4063515f426238a486141424107b112d546a75aa5d3c5defa368783c119abe6'
ASCII = '7e5d613bf44dabaec2ed2dd7ebe87e79515bb77ac071dad9d33823efc37c7914'
PATH = HERE/'spe10.json.gz'


def reservoir():
    archive = HERE.parents[1]/'.cache/spe10/SPE10.zip'
    if not archive.exists():
        archive.parent.mkdir(parents=True,exist_ok=True)
        temp = archive.with_suffix('.part')
        urlretrieve(URL,temp)
        assert hashlib.sha256(temp.read_bytes()).hexdigest()==DIGEST
        temp.replace(archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==DIGEST
    with ZipFile(archive) as source:
        ascii_data=source.read('spe_perm.dat')
        assert hashlib.sha256(ascii_data).hexdigest()==ASCII
        raw=np.fromstring(ascii_data,sep=' ').reshape(3,85,220,60)
        perm=loadmat(io.BytesIO(source.read('spe10_rock.mat')),simplify_cells=True)['rock']['perm']
    # MRST stores SI, whereas the original property file is in mD.
    factor=perm[0,0]/raw[0,0,0,0]
    assert abs(factor/9.869233e-16-1)<1e-6
    np.testing.assert_allclose(perm.T.reshape(raw.shape),raw*factor,rtol=1e-12,atol=0)
    return raw


def pressure(engine,material,field=False):
    a=material.ravel()[engine.cell]
    matrix=asm(darcy.diffusion,engine.basis,k=a[:,None])
    p=engine.left.astype(float)
    p[engine.free]=spsolve(matrix[engine.free][:,engine.free],-(matrix@p)[engine.free])
    reaction=matrix@p
    q=reaction[engine.left].sum()
    assert q>0 and abs(q+reaction[engine.right].sum())<1e-7*q
    if not field:
        return 1/q
    grad=engine.basis.interpolate(p).grad
    en=np.empty(material.size)
    en[engine.cell]=a*(np.square(grad).sum(axis=0)*engine.basis.dx).sum(axis=1)/q
    return 1/q,en.reshape(material.shape)


def physical(a, fast, ref):
    p=fast.potential(a)
    values=np.append(p,0.)[fast.dofs]
    values=values-values[:,0,None]
    energy=a.ravel()*np.einsum('ei,ij,ej->e',values,darcy.LOCAL,values)
    refp,field=pressure(ref,a,True)
    np.testing.assert_allclose([p[0],sum(energy)],refp,rtol=1e-7,atol=0)
    probs=release(field)
    mass=integer_vector(probs,Q)
    assert np.array_equal(mass,integer_vector(release(energy.reshape(a.shape)/p[0]),Q))
    b=mass[-33:].tolist()
    truth={}
    deviation=0.
    for fraction in (F(1,2),F(9,10)):
        ratios=[]
        for mask in MASKS:
            altered=a*np.where(mask<1,1-float(fraction),1)
            exact=pressure(ref,altered)/refp
            actual=fast.pressure(altered)/p[0]
            deviation=max(deviation,abs(actual/exact-1))
            ratios.append(exact)
        truth[str(fraction)]=ratios
    assert deviation<1e-7
    return dict(mass=mass[:-33].tolist(),background=b,truth=truth,solver_difference=deviation,
                rounding_l1=float(abs(mass/Q-probs).sum()),nominal_scaled=float(refp))


def study(row, deadline):
    m,b=row['mass'],row['background']
    try:
        common,_=select(m,b,'local')
        assert validate(m,b,common)
    except (AssertionError,ValueError,ArithmeticError):
        common={'decision':'unresolved'}
    row['arms']={'full':common}
    if common['decision']=='yes':
        affine=dict(type='common')
    else:
        affine=affine_solve(row)
        if common['decision']=='unresolved':
            common['allocation']=allocation(affine['joint']['x'])
    optimum=solve_record(row,deadline)
    linear,actual=affine_evaluate(row,optimum,affine)
    return dict(affine=affine,optimum=optimum,linear=linear,actual=actual,certificate=summarize(row,affine))


def check(row):
    opt,aff,cert=row['optimum'],row['affine'],row['certificate']
    assert bound_record(row,opt)==(opt['bounds'],opt['tail_bounds'])
    assert affine_evaluate(row,opt,aff)==(row['linear'],row['actual'])
    assert summarize(row,aff)==cert
    assert cert['caps']['1/2']['profile']>=row['actual'][0]
    for key,values in row['truth'].items():
        beta=F(key)
        floor=[float(v/k) for k,v in enumerate(curve(list(map(F,cert['lower_profile'])),beta),1)]
        actual=np.cumsum(sorted(values,reverse=True))/np.arange(1,34)
        # Rounding can perturb every hit share by at most the L1 mass error.
        allowance=float(beta/(1-beta)**2)*row['rounding_l1']
        assert np.all(np.array(floor)<=actual+allowance+1e-7)


def main(verify):
    if verify:
        with gzip.open(PATH,'rt') as f:
            rows=json.load(f)['rows']
        assert [r['layer'] for r in rows]==list(range(1,86))
        for r in rows:
            if 'reason' not in r:
                check(r)
        print('verified',sum('reason' not in r for r in rows),'of',len(rows))
        return
    start=process_time()
    raw=reservoir()
    fast,ref=Plenum(),Independent(32)
    rows=[]
    for i in range(85):
        row=dict(layer=i+1,i=i,rock='Tarbert' if i<35 else 'Upper Ness')
        try:
            if process_time()-start>1050:
                raise RuntimeError('CPU cap')
            x,y=raw[:2,i,94:126,22:38]
            assert (x>0).all() and np.array_equal(x,y)
            scale=float(np.sqrt(x.min()*x.max()))
            row.update(scale_md=scale,min_md=float(x.min()),max_md=float(x.max()),
                       window_sha=hashlib.sha256(x.astype('<f8').tobytes()).hexdigest())
            row.update(physical(np.repeat(x,2,axis=1)/scale,fast,ref))
            row.update(study(row,start+1060))
            check(row)
        except (RuntimeError,ValueError,ArithmeticError,AssertionError,np.linalg.LinAlgError) as exc:
            row['reason']=type(exc).__name__+' '+str(exc)
        rows.append(row)
        if (i+1)%10==0 or 'reason' in row or i==84:
            print(i+1,row.get('reason','checked'),round(process_time()-start,2),flush=True)
    data=dict(cpu_s=process_time()-start,rows=rows)
    blob=gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0)
    assert len(blob)<18*1024**2
    PATH.write_bytes(blob)
    main(True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
