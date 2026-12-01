"""Rebuild the simplex witnesses for every reported two-reply localization."""
import csv
from bisect import bisect_right
from fractions import Fraction as F
from itertools import accumulate, pairwise
from time import process_time

from compromise_verify import WEIGHT
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, read
from read_one import LIMIT, MENU
from regional_holdout import sources, tiles
from regional_rocks import fields
from regional_study import assemblies
from regional_verify import lower


def subsets(record,mixture):
    # Put the k*W column weights end-to-end and sample a common point modulo W.
    # Each resulting k-subset is a valid top-k supporting plane.
    if not mixture:
        return []
    k=record['k']
    z=record['z']
    ends=list(accumulate(z))
    assert ends[-1]==k*WEIGHT and max(z)<=WEIGHT and min(z)>=0
    cuts=[]
    totals=[0]*len(z)
    breaks=sorted({n%WEIGHT for n in ends}|{0,WEIGHT})
    for left,right in pairwise(breaks):
        ids=[bisect_right(ends,left+i*WEIGHT) for i in range(k)]
        assert len(set(ids))==k
        for i in ids:
            totals[i]+=right-left
        cuts.append(dict(s=F(record['s']),k=k,beta='1/2',indices=ids,points=[record['t'][i] for i in ids],
                         competitor=list(map(F,record['x'])),weight=mixture*(right-left)))
    assert totals==z
    return cuts


def main():
    start=process_time()
    models=sources()
    archive=read('regional-local.json.gz')
    saved={(r['site'],r['face'],str(r['tile']),r['read'],r['arm']):r for r in archive['rows']}
    old={(r['face'],str(r['tile']),r['read']):r['comparators'] for r in read('regional-calibration-witnesses.json.gz')}
    with (HERE/'regional-local.csv').open() as f:
        table={(r['site'],r['face'],r['tile'],int(r['read']),r['arm']):r for r in csv.DictReader(f)}
    seen=set()
    checked=0
    def verify(site,face,idx,sha,row,raw):
        nonlocal checked
        for model,_,pred,_,_ in models:
            read_idx=model[-1]
            loc=MENU[read_idx]
            for arm in ('matched','uniform'):
                key=site,face,str(idx),read_idx,arm
                d=saved[key]
                summary=table[key]
                assert summary['sha256']==sha
                records=d['comparators'] or old[face,str(idx),read_idx]
                positive=[int(g) for g,v in d['results'].items() if min(v['bounds'].values())>LIMIT]
                assert list(map(int,summary['regions'].split()))==positive
                assert int(summary['source_region_lower'])==min(d['results'][str(pred)]['bounds'].values())
                for g in sorted(set(positive)|{pred}):
                    res=d['results'][str(g)]
                    i,j=res['pair']
                    w=F(res['weight'])
                    assert F(records[i]['s'])==0<F(records[j]['s']) and 0<=w<=1
                    cuts=subsets(records[i],w)+subsets(records[j],1-w)
                    expected={k:lower(row,loc,cuts,v,g,'affine') for k,v in raw.items()}
                    assert expected==res['bounds']
                    checked+=1
                seen.add(key)
    src=models[0][1]
    verify('Descalvado','section3.vti','13/172','',src,assemblies(models[0][0],src))
    engines={'head':Independent(N),'flow':Plenum()}
    for face,idx,_,_,_,sha,a in tiles():
        row,raw=fields(engines,a)
        verify('Herten',face,idx,sha,row,raw)
    assert seen==table.keys()==saved.keys()
    print('verified',len(seen),'row/arm combinations,',checked,'regional bounds at three precisions; CPU',round(process_time()-start,2))


if __name__=='__main__':
    main()
