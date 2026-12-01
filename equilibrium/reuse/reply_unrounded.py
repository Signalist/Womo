"""Reprice the fixed all-reply proofs on each independently computed nominal flow field."""
from collections import Counter
import csv
from fractions import Fraction as F
import sys
from time import process_time

import numpy as np

from absolute import tail_costs
from aquifer_sources import windows as aquifers
from aquifer_study import OUTPUT
from before_read import PROOF, PUBLIC
from before_read_verify import verify_segment
from compromise_verify import ALLOCATION, Q
from fixed_geometry import materials, nominal_field
from pressure_gap import read
from read_one import LIMIT, MENU, condition, state, transport
from read_one_precision import exact_price, native
from read_one_study import Independent, N, Plenum, windows
from reply_precision import FILE, Knot, high_cap, low_cap


def raw_state(row, query, s, original_m, original_b):
    sub = condition(row,query,s)
    g,c = query
    q = row['mass'][g]
    assert q > 0 or original_m[g]==0
    value = original_m[g]*F(s,q) if q else F(0)
    m,b = original_m.copy(),original_b.copy()
    m[g]-=value
    b[c]+=value
    b[c+1]+=value
    scaled = dict(sub,mass=[Q*v for v in m],background=[Q*v for v in b])
    return sub,scaled,m,b


def real_shares(row,m,b,x):
    y,offset = b.copy(),0
    for amount,q,cols in zip(m,row['mass'],row['columns'],strict=True):
        local=x[offset:offset+len(cols)]
        assert min(local)>=0 and sum(local)==q*ALLOCATION
        for v,c in zip(local,cols,strict=True):
            hit = amount*(F(v,q*ALLOCATION) if q else int(c==cols[0]))
            y[c]+=hit
            y[c+1]+=hit
        offset+=len(cols)
    assert offset==len(x) and max(y)<1
    return y


def price_location(row,cert,loc,out,raw):
    if out['status']=='fail':
        s=out['reply']
        sub,_,m,b=raw_state(row,loc,s,*raw)
        candidates=[(cert,loc,None)]
        if out['ref'] is not None:
            candidates.insert(0,(out['ref'],None,out.get('extra')))
        for c,query,extra in candidates:
            lo=exact_price(sub,m,b,c,query,extra=extra)[0]
            if lo>LIMIT:
                return 'fail',lo
        return 'unresolved',lo
    nodes={}
    for key,ref in out['refs'].items():
        s=int(key)
        sub,scaled,m,b=raw_state(row,loc,s,*raw)
        x=ref['joint']['x'] if ref else transport(cert['joint']['x'],loc,sub['mass'][loc[0]])
        nodes[s]=scaled,tail_costs(real_shares(sub,m,b,x)),(ref or cert)['individual']
    cap=max(verify_segment((nodes[a],nodes[b])) for a,b,_ in out['intervals'])
    return ('pass' if cap<=LIMIT else 'unresolved'), cap


def last_location(row,cert,loc,raw):
    out=read(FILE.name)
    assert not out['unresolved']
    nodes={}
    for key,saved in out['knots'].items():
        s=int(key)
        node=Knot(row,cert,loc,s,saved)
        sub,scaled,m,b=raw_state(row,loc,s,*raw)
        node.sub=scaled
        node.y=real_shares(sub,m,b,saved['x'])
        nodes[s]=node
    cap=0
    for a,b,_,tiles in out['intervals']:
        ends=(nodes[a],nodes[b])
        cap=max(cap,low_cap(ends),*(high_cap(ends,F(u),F(v)) for u,v,_ in tiles))
    return ('pass' if cap<=LIMIT else 'unresolved'),cap


def cases():
    public=read(PUBLIC.name)
    outcomes=read(PROOF.name)
    keyed={(r['panel'],r['source'],r['index']):(r,o) for r,o in zip(public,outcomes,strict=True)}
    for panel,source in [('development',materials()),('reservoir',windows())]:
        for name,i,_,mat in source:
            if (panel,name,i) in keyed:
                r,o=keyed[panel,name,i]
                yield panel,name,str(i),mat,r['row'],r['coarse'],o['locations'],o['priced'],o['fixed']
    external=read(OUTPUT.name)
    for (site,face,z,x,raw),r in zip(aquifers(),external,strict=True):
        assert (site,face,z,x)==tuple(r[k] for k in ('site','face','z','x'))
        if r['guarantees']:
            yield 'aquifer',site,f'{face}/{z}/{x}',raw/np.sqrt(raw.min()*raw.max()),r['row'],r['coarse'],r['guarantees'],r['selections']['priced'],r['selections']['fixed']


def main():
    start=process_time()
    engines=[('head',Independent(N)),('flow',Plenum())]
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['panel','source','index','assembly','location','is_priced','is_fixed','digital','unrounded','bound'])
    count=0
    statuses=Counter()
    for panel,name,i,mat,row,cert,locations,priced,fixed in cases():
        for assembly,engine in engines:
            _,field=nominal_field(engine,mat)
            public=state(field)
            assert public['mass']==row['mass'] and public['background']==row['background']
            raw=native(field,None)
            count+=1
            for key,out in locations.items():
                idx=int(key)
                if out['status']=='unresolved':
                    assert (panel,i,idx)==('reservoir','39',priced)
                    digital='pass'
                    verdict,bound=last_location(row,cert,MENU[idx],raw)
                else:
                    digital=out['status']
                    verdict,bound=price_location(row,cert,MENU[idx],out,raw)
                writer.writerow([panel,name,i,assembly,idx,int(priced==idx),int(fixed==idx),digital,verdict,bound])
                statuses[digital,verdict]+=1
        assert process_time()-start<400
    print('nominal solves',count,'pair/classifications',dict(statuses),'CPU',round(process_time()-start,2),file=sys.stderr)


if __name__=='__main__':
    main()
