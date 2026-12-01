"""Verify finite-reply feasibility, affine extendibility and every direct LP exclusion."""
import csv
from fractions import Fraction as F
from math import ceil
from time import process_time

from compromise_verify import ALLOCATION, M, UNIT, WEIGHT
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from regional_holdout import sources, tiles
from regional_local_check import subsets
from regional_price import Price
from regional_rocks import fields
from regional_study import assemblies
from regional_transfer_check import competitor_gap
from regional_verify import realized, state_at


def verify(row,loc,item,refs,raw):
    g=item['group']
    refmap={(F(r['s']),r['k']):r for r in refs}
    if item['mode']=='two':
        refmap={p:r for p,r in refmap.items() if p[1]==(2 if p[0]==0 else 1)}
    qs=sorted({s for s,_ in refmap})
    assert len(qs)==2 and qs[0]==0
    v=qs[1]/row['mass'][loc[0]]
    p0,p1=item['props']
    selected=[]
    for plane in item['cuts']:
        ref=refmap[F(plane['s']),plane['k']]
        selected.extend(subsets(dict(plane,x=ref['x']),F(plane['w'],WEIGHT)))
    full={j:cols for j,cols in enumerate(condition(row,loc,0)['columns']) if j!=g and len(cols)>1}
    for name,field in raw.items():
        lo=Price(row,loc,selected,field).score('affine',full)
        hi=0
        start_mass=state_at(row,loc,0,field)[1]
        end_mass=start_mass[g] if g!=loc[0] else F(0)
        left=[start_mass[g]*F(w,ALLOCATION) for w in p0[g]]
        initial=None
        for s in qs:
            model=state_at(row,loc,s,field)
            sub,m,b=model
            hits=b.copy()
            for j,cols in enumerate(sub['columns']):
                weights=p1[j] if s else p0[j]
                assert len(weights)==len(cols) and min(weights)>=0 and sum(weights)==ALLOCATION
                if j==g and s:
                    sample=[(1-v)*x+v*end_mass*F(w,ALLOCATION) for x,w in zip(left,weights,strict=True)]
                    extension=[(z-(1-v)*x)/v for x,z in zip(left,sample,strict=True)]
                    assert min(extension)>=0 and sum(extension)==end_mass
                else:
                    sample=[m[j]*F(w,ALLOCATION) for w in weights]
                assert min(sample)>=0 and sum(sample)==m[j]
                for c,amount in zip(cols,sample,strict=True):
                    hits[c]+=amount
                    hits[c+1]+=amount
            assert len(hits)==M
            ordered=sorted(hits,reverse=True)
            for (t,k),ref in refmap.items():
                if s!=t:
                    continue
                witness=sorted(realized(model,ref['x']),reverse=True)
                excess=sum(a/(2-a)-b/(2-b) for a,b in zip(ordered[:k],witness[:k],strict=True))/k
                gap=competitor_gap(model,ref)
                hi=max(hi,ceil(UNIT*(excess+gap)))
        assert [lo,hi]==item['bounds'][name] and lo<=hi


def main():
    start=process_time()
    models=sources()
    archive=read('regional-joint-pair.json.gz')
    entries={}
    for r in archive['rows']:
        entries.setdefault((r['site'],r['face'],str(r['tile'])),[]).append(r)
    with (HERE/'regional-joint-pair.csv').open() as f:
        summary=list(csv.DictReader(f))
    local={(r['site'],r['face'],str(r['tile']),r['read'],r['arm']):r['comparators'] for r in read('regional-local.json.gz')['rows']}
    original={(r['face'],str(r['tile']),r['read']):r['comparators'] for r in read('regional-calibration-witnesses.json.gz')}
    checked=0
    def verify_tile(site,face,idx,sha,row,raw):
        nonlocal checked
        for r in entries[site,face,str(idx)]:
            record=summary[checked]
            assert all(str(r[k])==record[k] for k in ('site','face','tile','arm','mode','group','read'))
            assert record['sha256']==sha
            lo=min(b[0] for b in r['bounds'].values())
            hi=max(b[1] for b in r['bounds'].values())
            assert int(record['lower'])==lo and int(record['upper'])==hi
            assert record['status']==('necessary' if lo>LIMIT else 'pair feasible' if hi<=LIMIT else 'unresolved')
            refs=local[site,face,str(idx),r['read'],r['arm']] or original[face,str(idx),r['read']]
            verify(row,MENU[r['read']],r,refs,raw)
            checked+=1
    src=models[0][1]
    verify_tile('Descalvado','section3.vti','13/172','',src,assemblies(models[0][0],src))
    engines={'head':Independent(N),'flow':Plenum()}
    for face,idx,_,_,_,sha,a in tiles():
        row,raw=fields(engines,a)
        verify_tile('Herten',face,idx,sha,row,raw)
    assert checked==len(summary)==len(archive['rows'])
    print('verified',checked,'two-reply brackets at three precisions; CPU',round(process_time()-start,2))


if __name__=='__main__':
    main()
