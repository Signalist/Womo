"""Bound the best attainable transfer with frozen reply positions, tangents and weights."""
import csv
from fractions import Fraction as F
from math import ceil, floor
from time import process_time

import numpy as np

from compromise import Program
from compromise_verify import ALLOCATION, UNIT, WEIGHT
from delivery_pump import dual_lower
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE
from read_one import LIMIT, MENU, condition
from read_one_study import write
from regional_fit import references
from regional_holdout import Transfer, sources, tiles
from regional_price import Price
from regional_rocks import fields, mandatory, test
from regional_summary import check_rule
from regional_verify import lower, realized, state_at


def competitors(row,loc,cuts,budget):
    refs={}
    for s,k in sorted({(c['s'],c['k']) for c in cuts}):
        near=condition(row,loc,round(s))
        actual=condition(row,loc,s)
        solver=Program(near)
        ref,_=solver.solve(np.array([k]),None,32)
        budget['lp']+=solver.calls
        x=[]
        for amount,other,cols in zip(near['mass'],actual['mass'],actual['columns'],strict=True):
            block=ref['x'][len(x):len(x)+len(cols)]
            assert sum(block)==amount*ALLOCATION and (amount or not other)
            x.extend([F(a,amount)*other for a in block] if amount else block)
        refs[s,k]=dict(ref,x=x)
    return refs


def witnesses(face,tile,read,refs):
    return dict(face=face,tile=tile,read=read,comparators=[
        dict(s=str(s),k=k,x=[str(v) for v in ref['x']],t=ref['t'],z=ref['z'])
        for (s,k),ref in refs.items()])


def interval(row,loc,g,cuts,refs,field):
    # The linear part of the challenge is unchanged. Only the comparator costs
    # can move. Enclose their best possible values with feasible and dual prices.
    calibrated=[dict(c,competitor=refs[c['s'],c['k']]['x']) for c in cuts]
    p=Price(row,loc,calibrated,field)
    signed=p.off+sum(p.cost(j,'affine') if j==g else p.cost(j,'fixed',cols)
                     for j,cols in enumerate(p.cols))
    slack=F(0)
    for c in calibrated:
        s,k=c['s'],c['k']
        model=state_at(row,loc,s,field)
        values=sorted(realized(model,c['competitor']),reverse=True)
        feasible=sum(v/(2-v) for v in values[:k])/k
        lb=F(dual_lower(*model,k,refs[s,k]),UNIT)
        assert lb<=feasible
        slack+=F(c['weight'],WEIGHT)*(feasible-lb)
    lo=max(0,floor(UNIT*signed))
    hi=max(0,ceil(UNIT*(signed+slack)))
    assert lo<=hi
    if lo>LIMIT:
        assert lo==lower(row,loc,calibrated,field,g,'affine')
    return lo,hi


def run():
    models=sources()
    budget=dict(start=process_time(),lp=0,max_lp=6000,cpu_cap=240)
    engines={'head':Independent(N),'flow':Plenum()}
    with (HERE/'regional-holdout.csv').open() as f:
        prior={(r['face'],int(r['tile']),int(r['read'])):r for r in csv.DictReader(f)}
    out,oracle,proofs=[],[],[]
    price_calls=0
    for face,idx,rank,y,x,sha,a in tiles():
        row,raw=fields(engines,a)
        for key,src,g,cuts,_ in models:
            loc=MENU[key[-1]]
            base=prior[face,idx,key[-1]]
            assert base['sha256']==sha
            transported=Transfer(src,row,loc).cuts(cuts)
            previous=budget['lp']
            refs=competitors(row,loc,transported,budget)
            proofs.append(witnesses(face,idx,key[-1],refs))
            price_calls+=budget['lp']-previous
            brackets={k:interval(row,loc,g,transported,refs,v) for k,v in raw.items()}
            lower_bound=min(v[0] for v in brackets.values())
            ceiling=max(v[1] for v in brackets.values())
            d=dict(face=face,tile=idx,rank=rank,y=y,x=x,sha256=sha,read=key[-1],group=g,
                   **{'calibrated_'+k:v[0] for k,v in brackets.items()},
                   **{'ceiling_'+k:v[1] for k,v in brackets.items()},
                   necessity=int(lower_bound>LIMIT),excluded_even_with_optimal_cost=int(ceiling<=LIMIT),
                   primary_reference=base['oracle'],primary_regions=base['oracle_regions'],
                   second_reference='',second_regions='')
            if rank in (3,17):
                q=row['mass'][loc[0]]
                cond=references(row,loc,sorted({i*q//16 for i in range(17)}),budget)
                common=test(row,loc,raw,cond,budget,'affine',(1,2))
                d['second_reference']=common['status']
                entry=dict(face=face,tile=idx,read=key[-1],result=common)
                if common['status']=='pass':
                    assert check_rule(row,loc,common['rule'],raw)<=LIMIT and lower_bound<=LIMIT
                if common['status']=='fail':
                    bounds=mandatory(row,loc,common['cuts'],raw)
                    needed=[j for j,v in bounds.items() if min(v['affine'].values())>LIMIT]
                    for j in needed:
                        assert {k:lower(row,loc,common['cuts'],v,j,'affine') for k,v in raw.items()}==bounds[j]['affine']
                    entry['bounds']=bounds
                    d['second_regions']=' '.join(map(str,needed))
                oracle.append(entry)
            out.append(d)
        if rank==27:
            print(face,'cumulative',budget['lp'],round(process_time()-budget['start'],2),flush=True)
        assert budget['lp']<=budget['max_lp'] and process_time()-budget['start']<=budget['cpu_cap']
    assert price_calls==5*168 and len(oracle)==24 and len(out)==336
    with (HERE/'regional-calibrated.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    write(HERE/'regional-calibrated.json.gz',dict(oracle=oracle,calibration_lp=price_calls,
          lp=budget['lp'],solves=336,cpu=process_time()-budget['start']))
    write(HERE/'regional-calibration-witnesses.json.gz',proofs)


if __name__=='__main__':
    run()
