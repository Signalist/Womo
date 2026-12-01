"""Recheck transported and recalibrated certificates using saved witnesses and no pressure LPs."""
import csv
from fractions import Fraction as F
from math import ceil, floor
from time import process_time

from compromise_verify import POINT, Q, UNIT, WEIGHT
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, read
from read_one import MENU
from regional_holdout import Transfer, sources, tiles
from regional_rocks import fields
from regional_verify import lower, realized, state_at, upper


def competitor_gap(model,entry):
    k=entry['k']
    x=entry['x']
    z=entry['z']
    assert sum(z)==k*WEIGHT and min(z)>=0 and max(z)<=WEIGHT
    assert all(0<=n<POINT for n in entry['t'])
    # Reconstruct the conditional vertex minimizing these pressure tangents.
    anchors=[F(n,POINT) for n in entry['t']]
    slopes=[F(w,k*WEIGHT)*2/(2-h)**2 for w,h in zip(z,anchors,strict=True)]
    sub,m,b=model
    best=b.copy()
    for mass,cols in zip(m,sub['columns'],strict=True):
        c=min(cols,key=lambda c:slopes[c]+slopes[c+1])
        best[c]+=mass
        best[c+1]+=mass
    limit=sum(F(w,k*WEIGHT)*h/(2-h)+s*(v-h) for w,h,s,v in zip(z,anchors,slopes,best,strict=True))
    lower_cost=F(max(0,floor(UNIT*limit)),UNIT)
    ys=sorted(realized(model,x),reverse=True)
    upper_cost=sum(v/(2-v) for v in ys[:k])/k
    assert upper_cost>=lower_cost
    return upper_cost-lower_cost


def main():
    start=process_time()
    with (HERE/'regional-calibrated.csv').open() as f:
        calibrated={(r['face'],int(r['tile']),int(r['read'])):r for r in csv.DictReader(f)}
    with (HERE/'regional-holdout.csv').open() as f:
        frozen={(r['face'],int(r['tile']),int(r['read'])):r for r in csv.DictReader(f)}
    archived={(v['face'],v['tile'],v['read']):v['comparators'] for v in read('regional-calibration-witnesses.json.gz')}
    assert calibrated.keys()==frozen.keys()==archived.keys() and len(archived)==336
    engines={'head':Independent(N),'flow':Plenum()}
    sources_by_read=sources()
    seen=set()
    total=0
    for face,idx,rank,y,x,sha,a in tiles():
        row,raw=fields(engines,a)
        for key,src,g,cuts,policy in sources_by_read:
            dest=face,idx,key[-1]
            old,new=frozen[dest],calibrated[dest]
            assert sha==old['sha256']==new['sha256'] and str(g)==new['group']
            loc=MENU[key[-1]]
            transfer=Transfer(src,row,loc)
            moved=transfer.cuts(cuts)
            rule=transfer.rule(policy)
            refs={(F(r['s']),r['k']):dict(r,x=list(map(F,r['x']))) for r in archived[dest]}
            assert refs.keys()=={(c['s'],c['k']) for c in moved}
            total+=len(refs)
            chosen=[dict(c,competitor=refs[c['s'],c['k']]['x']) for c in moved]
            for k,v in raw.items():
                assert lower(row,loc,moved,v,g,'affine')==int(old['lower_'+k])
                assert upper(row,loc,rule,v,(1,2),verify_saved=False)==int(old['upper_'+k])
                signed=lower(row,loc,chosen,v,g,'affine',signed=True)
                assert max(0,floor(signed*UNIT))==int(new['calibrated_'+k])
                gaps={sk:competitor_gap(state_at(row,loc,sk[0],v),r) for sk,r in refs.items()}
                cap=signed+sum(F(c['weight'],WEIGHT)*gaps[c['s'],c['k']] for c in moved)
                assert max(0,ceil(UNIT*cap))==int(new['ceiling_'+k])
            seen.add(dest)
    assert seen==archived.keys() and total==840
    print('336 reads and 840 competitor witnesses, three precisions, 336 nominal solves, zero LPs, CPU',
          round(process_time()-start,2))


if __name__=='__main__':
    main()
