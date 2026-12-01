"""Verify continuous policies under the preregistered Bolstern observation interface."""
from itertools import pairwise
from time import perf_counter, process_time

from pair_transfer import Independent,N,Plenum
from pressure_gap import HERE,read
from read_one import LIMIT,MENU,condition
from read_one_study import write
from regional_bolstern import tiles
from regional_feasibility import investigate
from regional_fit import Space,fit,references
from regional_refine import balance
from regional_rocks import fields,mandatory,test
from regional_study import confirmed
from regional_two import archive_rule


def remote(row,loc,raw,refs,budget):
    g=8
    cols=condition(row,loc,0)['columns'][g]
    q=row['mass'][loc[0]]
    for pair in pairwise(cols):
        if pair[1]!=pair[0]+1:
            continue
        space=Space(row,loc,sorted(refs),'affine',{g:pair})
        weights,_,_=fit(space,refs,budget)
        ends=space.allocations(weights)
        nodes,policy=balance(row,loc,[ends[0],ends[-1]],exchange=(g,*pair))
        proof=confirmed(row,loc,nodes,policy,budget,raw,depth=4)
        if proof and max(proof['checked'].values())<=LIMIT:
            return archive_rule(nodes,policy,proof)


def main():
    start, wall = process_time(),perf_counter()
    previous=read('regional-bolstern.json.gz')
    old={(v['tile'],v['read']):v for v in previous['rows']}
    engines={'head':Independent(N),'flow':Plenum()}
    results=[]
    for i,y,x,sha,a in tiles():
        row,raw=fields(engines,a)
        for rid in (59,61):
            entry=old[i,rid]
            assert sha==entry['sha256']
            loc=MENU[rid]
            q=row['mass'][loc[0]]
            groups={z['group'] for z in entry['arms'] if z['status']=='necessary'}
            budget=dict(start=start,cpu_cap=2000-previous['cpu'],max_lp=1600,lp=0)
            d=dict(tile=i,read=rid,sha256=sha,groups=sorted(groups))
            if not groups or 8 in groups:
                refs=references(row,loc,sorted({j*q//16 for j in range(17)}),budget)
            if not groups:
                res=test(row,loc,raw,refs,budget,'affine',(1,2))
                d['affine']=res
                if res['status']=='fail':
                    d['mandatory']=mandatory(row,loc,res['cuts'],raw)
                    groups.update(g for g,b in d['mandatory'].items() if min(b['affine'].values())>LIMIT)
            if 8 in groups:
                d['remote']=remote(row,loc,raw,refs,budget)
            affine=d.get('affine',{}).get('status')
            if not d.get('remote') and affine!='pass':
                local=dict(budget,lp=0,max_lp=300)
                d['construction']=investigate(row,raw,rid,local)
                budget['lp']+=local['lp']
            d['lp']=budget['lp']
            results.append(d)
        print(i,[v.get('affine',{}).get('status') for v in results[-2:]],round(process_time()-start,1),flush=True)
        assert sum(v['lp'] for v in results)+previous['conditional']+previous['joint']<=70000
    cpu=process_time()-start
    assert cpu+previous['cpu']<2000
    write(HERE/'regional-bolstern-policy.json.gz',dict(rows=results,solves=96,cpu=cpu,wall=perf_counter()-wall))


if __name__=='__main__':
    main()
