"""Deep all-reply check of the single undecided common affine rule on the CT panel."""
from fractions import Fraction as F
from math import ceil, floor
from time import process_time

from pair_transfer import Independent, N, Plenum, sections
from pressure_gap import HERE, read
from read_one import LIMIT, MENU
from read_one_study import write
from regional_fit import Space, fit, references
from regional_rocks import core_data, fields
from regional_study import confirmed
from regional_two import archive_rule


def run():
    old=read('regional-sparse-doddington.json.gz')
    record,=[r for r in old['rows'] if r['common']=='unresolved']
    i=record['index']
    _,_,_,a=next(v for v in sections(core_data('doddington')[0]) if v[0]==i)
    budget=dict(start=process_time(),cpu_cap=150,lp=0,max_lp=2200)
    row,raw=fields({'head':Independent(N),'flow':Plenum()},a)
    loc=MENU[41]
    q=row['mass'][loc[0]]
    knots=[0,q]
    space=Space(row,loc,knots,'affine',{})
    ends=[list(map(F,v)) for v in record['refinements'][-1]['rule']['endpoints']]
    refs={}
    attempts=[]
    for j in range(5):
        proof=confirmed(row,loc,knots,ends,budget,raw,depth=12)
        attempts.append(archive_rule(knots,ends,proof))
        if not proof or max(proof['checked'].values())<=LIMIT or j==4:
            break
        worst=max(proof['cells'],key=lambda c:max(p['cap'] for p in c['proofs']))
        a,b=F(worst['a']),F(worst['b'])
        pts={v for x in (a,b,(a+b)/2) for n in (floor(x),ceil(x)) for v in (n-1,n,n+1) if 0<=v<=q}
        pts.update(j*q//64 for j in range(65))
        if not pts-refs.keys():
            break
        refs.update(references(row,loc,sorted(pts-refs.keys()),budget))
        weights,_,_=fit(space,refs,budget)
        ends=space.allocations(weights)
    elapsed=process_time()-budget['start']
    assert budget['lp']<=2200 and elapsed<=150
    print('section',i,[v['proof']['checked'] if v['proof'] else None for v in attempts],budget['lp'],round(elapsed,2))
    write(HERE/'regional-last.json.gz',dict(index=i,attempts=attempts,solves=2,lp=budget['lp'],cpu=elapsed))


if __name__=='__main__':
    run()
