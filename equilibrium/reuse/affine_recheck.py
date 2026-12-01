"""Check affine lower certificates by constructing both minimizing endpoints."""
import argparse
import csv
from fractions import Fraction as F
from math import floor
import sys

from absolute import shares
from affine_reply import OUT, problem
from affine_transfer import OUT as TRANSFER, cases
from compromise_verify import POINT, Q, UNIT, WEIGHT
from local import M
from pressure_gap import read
from read_one import LIMIT, MENU, condition


def check(row,loc,cuts,beta,raw=None):
    q=row['mass'][loc[0]]
    planes=[]
    assert sum(c['weight'] for c in cuts)==WEIGHT
    for c in cuts:
        assert 0<c['weight']<=WEIGHT and 0<=c['s']<=q
        ids=c['indices']
        assert len(ids)==len(set(ids))==c['k'] and all(0<=j<M for j in ids)
        sub=condition(row,loc,c['s'])
        if raw is None:
            hits=shares(sub,c['competitor'])
        else:
            from reply_unrounded import raw_state, real_shares
            _,_,mass,background=raw_state(row,loc,c['s'],*raw)
            hits=real_shares(sub,mass,background,c['competitor'])
        ys=sorted(hits,reverse=True)[:c['k']]
        alt=sum(beta*y/(1-beta*y) for y in ys)/c['k']
        plane={}
        for j,n in zip(ids,c['points'],strict=True):
            assert 0<=n<POINT
            z=F(n,POINT)
            slope=beta/(1-beta*z)**2
            intercept=beta*z/(1-beta*z)-slope*z
            plane[j]=(slope,intercept)
        planes.append((F(c['s'],q),F(c['weight'],WEIGHT),alt,plane))
    endpoints=[]
    for side,s in enumerate((0,q)):
        sub=condition(row,loc,s)
        if raw is None:
            hits=[F(n,Q) for n in sub['background']]
            mass=[F(n,Q) for n in sub['mass']]
        else:
            _,_,mass,hits=raw_state(row,loc,s,*raw)
        def direction(col):
            return sum(w*(t if side else 1-t)*sum(p[j][0] for j in (col,col+1) if j in p)/len(p)
                       for t,w,_,p in planes)
        for n,cols in zip(mass,sub['columns'],strict=True):
            j=min(cols,key=direction)
            assert all(direction(k)>=direction(j) for k in cols)
            hits[j]+=n
            hits[j+1]+=n
        endpoints.append(hits)
    total=F(0)
    for t,w,alt,plane in planes:
        y=[(1-t)*u+t*v for u,v in zip(*endpoints,strict=True)]
        total+=w*(sum(slope*y[j]+offset for j,(slope,offset) in plane.items())/len(plane)-alt)
    return floor(UNIT*total)


def main():
    source=read(OUT.name)
    row,loc=problem()
    assert all(c['beta']=='1' for c in source['cuts'])
    assert check(row,loc,source['cuts'],F(1))==source['lower']
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['panel','source','record','location','strength','affine_lower_units','excludes_all_affine'])
    for b in (F(1,4),F(1,2),F(3,4),F(9,10),F(1)):
        n=check(row,loc,source['cuts'],b)
        writer.writerow(['discovery','Upper Ness',39,MENU.index(loc),str(b),n,int(n>LIMIT)])
    for (panel,site,i,idx,row),d in zip(cases(),read(TRANSFER.name),strict=True):
        assert (panel,site,i,idx)==(d['panel'],d['source'],d['index'],d['idx'])
        assert all(c['beta']=='1/2' for c in d['cuts'])
        n=check(row,MENU[idx],d['cuts'],F(1,2))
        assert n==d['lower']
        writer.writerow([panel,site,i,idx,'1/2',n,int(n>LIMIT)])


def unrounded():
    from collections import defaultdict
    from time import process_time
    from fixed_geometry import nominal_field
    from read_one import state
    from read_one_precision import native
    from reply_unrounded import Independent, N, Plenum, cases as fields
    start=process_time()
    records=defaultdict(list)
    for r in read(TRANSFER.name):
        records[r['panel'],r['source'],r['index']].append(r)
    engines=[('head',Independent(N)),('flow',Plenum())]
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['panel','source','record','assembly','location','lower','excludes_all_affine'])
    calls=checks=0
    for panel,source,i,mat,row,*_ in fields():
        selected=records.get((panel,source,i),[])
        if not selected:
            continue
        for name,engine in engines:
            _,f=nominal_field(engine,mat)
            calls+=1
            assert all(state(f)[k]==row[k] for k in ('mass','background'))
            raw=native(f,None)
            for r in selected:
                n=check(row,MENU[r['idx']],r['cuts'],F(1,2),raw)
                assert (n>LIMIT)==(r['lower']>LIMIT)
                w.writerow([panel,source,i,name,r['idx'],n,int(n>LIMIT)])
                checks+=1
    assert calls<=70 and checks==2*sum(map(len,records.values())) and process_time()-start<90
    print('nominal solves',calls,'checks',checks,'CPU',round(process_time()-start,3),file=sys.stderr)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--unrounded',action='store_true')
    if p.parse_args().unrounded:
        unrounded()
    else:
        main()
