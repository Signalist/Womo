"""Independent integer enumeration and physical audit of the external panel."""
import hashlib
import numpy as np
from panel import HERE,CACHE,RADII,THRESHOLDS,load,specimen
from check_service import path_length
from model import MASKS,POSITIONS,darcy

def main():
    p,d=load('predictions'),load('deployments')
    assert hashlib.sha256((HERE/'predictions.json').read_bytes()).hexdigest()==d['prediction_sha256']
    images={r['id']:r for r in load('images')}
    assert set(images)=={f'S{i}' for i in range(1,10)}
    for name,info in images.items():
        with (CACHE/(name+'.raw')).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==info['raw_sha256']
    validator=darcy.Audit()
    seen=set()
    for r,z in zip(p['rows'],d['rows'],strict=True):
        assert (r['id'],r['i'])==(z['id'],z['i']) and (r['id'],r['i']) not in seen
        seen.add((r['id'],r['i']))
        mat,meta=specimen(images[r['id']],r['i'])
        assert meta['sha256']==r['sha256'] and meta['zyx']==r['zyx']
        truth,energies=[],[]
        for g in range(8):
            ag=darcy.transform(mat,g)
            nominal,en=darcy.solve(ag)
            np.testing.assert_allclose([nominal,validator.score(ag)],r['scale'],rtol=1e-11)
            truth.append([validator.score(ag*np.where(m,.18,1.))/r['scale'] for m in MASKS])
            energies.append(en.ravel()/r['scale'])
        np.testing.assert_allclose(truth,r['scores'],atol=1e-11,rtol=0)
        risk=np.max(truth,axis=1)
        codes=np.rint(1e6*np.array(truth)).astype(int)
        for key,mode in r['modes'].items():
            values=np.array([round(1e6*sum(en[i] for i in POSITIONS[int(key)])) for en in energies])
            assert np.array_equal(values,mode['signals'])
            for h,radius in enumerate(RADII):
                ys=np.arange(values.min()-radius,values.max()+radius+1)
                bits=(abs(ys[:,None]-values)<=radius)@(1<<np.arange(8))
                classes=[[g for g in range(8) if b & (1<<g)] for b in np.unique(bits) if b]
                for t,target in enumerate(THRESHOLDS):
                    longest=[max(path_length(group,codes,risk<=target,g) for group in classes if g in group)
                             for g in range(8)]
                    assert longest==mode['tasks'][t]['worst'][h]
        assert len({tuple(row[:3]) for row in z['records']})==40*len(r['modes'])
        for g,t,idx,yes,n,y,path,sec in z['records']:
            target=THRESHOLDS[t]
            assert yes==(risk[g]<=target) and sec>0
            mode=r['modes'][str(idx)]
            assert len(path)==mode['tasks'][t]['worst'][2][g]
            if n:
                group=[i for i,c in enumerate(mode['signals']) if abs(c-y)<=100]
                assert g in group
                for j,c in path:
                    assert c==codes[g,j]
                    group=[i for i in group if codes[i,j]==c]
                assert all((risk[i]<=target)==yes for i in group)
            else:
                assert y is None and not path and len(set(risk<=target))==1
    assert len(seen)==144
    print('Verified 9 raw image hashes, 144 crops, 3,456 physical reference solves, '
          'all integer-corruption classes and every physically replayed path.')
if __name__=='__main__':
    main()
