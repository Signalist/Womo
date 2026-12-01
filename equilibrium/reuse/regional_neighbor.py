"""Test unrestricted motion of the queried residual pair at the second aquifer read."""
from math import ceil, floor
from time import process_time
from fractions import Fraction as F

from affine_panel_check import parents
from affine_transfer import cases
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from read_one_study import write
from regional_fit import Space, fit, references
from regional_price import Price
from regional_refine import balance
from regional_rocks import mandatory
from regional_study import assemblies, confirmed
from regional_two import archive_rule


def run():
    old=read('regional-aquifer.json.gz')
    key=tuple(old['rows'][1]['case'])
    row=next(r for *i,r in cases() if tuple(i)==key)
    budget=dict(start=process_time(),cpu_cap=150-old['cpu'],lp=0,max_lp=4000-old['lp'])
    loc=MENU[key[-1]]
    raw=assemblies(key,row)
    q=row['mass'][loc[0]]
    pool={loc[0]:condition(row,loc,0)['columns'][loc[0]]}
    _,parent=parents()[key[:3]]
    pts={j*q//16 for j in range(17)}|set(map(int,parent[str(key[-1])]['refs']))
    refs={}
    attempts=[]
    for i in range(5):
        extra=pts-refs.keys()
        if not extra or budget['lp']+2*len(extra)+70>budget['max_lp']:
            break
        refs.update(references(row,loc,sorted(extra),budget))
        space=Space(row,loc,sorted(refs),'affine',pool)
        _,_,cuts=fit(space,refs,budget,unrestricted_knots=True)
        bounds={name:Price(row,loc,cuts,v).score('affine',pool) if cuts else 0 for name,v in raw.items()}
        a=dict(cuts=cuts,lower=bounds,samples=sorted(refs))
        attempts.append(a)
        if min(bounds.values())>LIMIT:
            a['other_regions']=mandatory(row,loc,cuts,raw)
            break
        packed,_,_=fit(space,refs,budget)
        ends=space.allocations(packed)
        nodes,x=balance(row,loc,[ends[0],ends[-1]])
        proof=confirmed(row,loc,nodes,x,budget,raw,depth=7)
        a['rule']=archive_rule(nodes,x,proof)
        if proof and max(proof['checked'].values())<=LIMIT:
            break
        failing=sorted((proof or {}).get('cells',[]),key=lambda c:-max(p['cap'] for p in c['proofs']))[:4]
        pts={z for c in failing for v in (c['a'],c['b'],F(c['a']+c['b'],2)) for z in (floor(v),ceil(v))}
        if not pts-refs.keys():
            grid=32 if i==0 else 64
            pts={j*q//grid for j in range(grid+1)}
    elapsed=process_time()-budget['start']
    assert budget['lp']<=budget['max_lp'] and elapsed<=budget['cpu_cap']
    print([(a['lower'],(a.get('rule',{}).get('proof') or {}).get('checked')) for a in attempts],
          budget['lp'],elapsed)
    write(HERE/'regional-neighbor.json.gz',dict(case=key,attempts=attempts,lp=budget['lp'],cpu=elapsed,solves=2))


if __name__=='__main__':
    run()
