"""Check the unrestricted hinge and the frozen repeat on two carbonate scans."""
import argparse
import gzip
import json
from fractions import Fraction as F
from pathlib import Path
from time import process_time

import numpy as np

from pair_hinge import certify_free, verify_policy
from pair_transfer import GROUPS, HERE, Independent, N, Plenum, TOL, inspect, nominal_field
from pair_transfer import read_volume, release, sections
from pair_rule import Record, canonical

CARBONATES=[
    ('ketton','1780582','f314088fee94181d0c79b0e56b7cf830','Ketton_segmented/Ket_4.52.raw'),
    ('estaillades','1780585','716c4dc5d4664c76e7b416e55070f304','Estaillades_segmented/Est_4.52.raw'),
]


def check(rec,proofs):
    free=certify_free(rec,(1,2),TOL)
    if proofs[-1]['status']=='pass':
        assert free['status']!='fail'
    checks=[]
    for (ks,_),p in zip([*GROUPS,((1,2),2)],[*proofs,free],strict=True):
        if p['status']!='pass':
            checks.append(None)
            continue
        rule=dict(p,knots=list(map(F,p['knots'])),values=list(map(F,p['values'])))
        cap=verify_policy(rec,ks,rule,TOL)
        # Also re-evaluate the delivered line against direct sorted pressures on a fixed grid.
        knots=np.asarray(rule['knots'],float); values=np.asarray(rule['values'],float)
        t=np.linspace(0,1,65)
        base=(1-t[:,None])*np.asarray(rec.left,float)+t[:,None]*np.asarray(rec.right,float)
        x=np.interp(t,knots,values)
        balance=np.clip((base[:,1]-base[:,0])/2,0,float(rec.capacity))
        def score(local):
            hits=base.copy()
            hits[:,0]+=local; hits[:,1]-=local
            return np.sort(1/(1-hits/2),axis=1)[:,::-1]
        diff=score(x)-score(balance)
        grid=max(float(np.max(np.mean(diff[:,:k],axis=1))) for k in ks)
        assert cap<=TOL and grid<=float(cap)+1e-13
        checks.append(dict(exact_upper=cap,direct_grid_max=grid))
    return dict(free=free,checks=checks,primary=[p['status'] for p in proofs])


def run(out):
    start=process_time()
    test=canonical()
    assert certify_free(test,(1,2),F(1,10**6))['status']=='fail'
    assert certify_free(test,(1,2),TOL)['status']=='pass'
    constant=Record((F(0),F(1,100)),(F(0),F(1,100)),F(1,100))
    assert certify_free(constant,(1,2),TOL)['status']=='pass'
    original=json.load(gzip.open(HERE/'pair-transfer.json.gz','rt'))
    rows=[]
    for d in original['rows']:
        row=dict(core='doddington',index=d['index'],z=d['z'],sha256=d['sha256'],assemblies={})
        for name,a in d['assemblies'].items():
            rec=Record(tuple(map(F,a['left'])),tuple(map(F,a['right'])),F(a['capacity']))
            row['assemblies'][name]=check(rec,a['proofs'])
        rows.append(row)
    engines={'head':Independent(N),'flow':Plenum()}
    hashes={'doddington':original['sha256']}
    for core,file_id,md5,member in CARBONATES:
        volume,hashes[core]=read_volume(core,'https://ndownloader.figshare.com/files/'+file_id,md5,member)
        for i,z,pixel_hash,a in sections(volume):
            row=dict(core=core,index=i,z=z,sha256=pixel_hash,assemblies={})
            for name,engine in engines.items():
                p,field=nominal_field(engine,a)
                rec=release(field)
                proofs=inspect(rec,False)
                row['assemblies'][name]=dict(p=p,left=rec.left,right=rec.right,capacity=rec.capacity,
                                            proofs=proofs,**check(rec,proofs))
            rows.append(row)
    for row in rows:
        a,b=row['assemblies'].values()
        assert a['primary']==b['primary'] and a['free']['status']==b['free']['status']
        if 'p' in a:
            assert abs(a['p']-b['p'])<1e-9
        print(row['core'],row['index'],a['primary'],a['free']['status'])
    elapsed=process_time()-start
    assert elapsed<240
    out.write_bytes(gzip.compress(json.dumps(dict(rows=rows,hashes=hashes,cpu=elapsed,solves=64),
                                             default=str,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'pair-rocks.json.gz')
    run(p.parse_args().out)
