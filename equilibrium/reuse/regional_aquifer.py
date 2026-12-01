"""Compare the two certified nonlinearity locations for reads of the same aquifer region."""
from itertools import pairwise
from time import process_time

from affine_panel_check import parents
from affine_transfer import cases
from compromise_verify import UNIT
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from read_one_study import write
from regional_fit import Space, fit, references
from regional_price import Price, challengers
from regional_refine import balance
from regional_study import assemblies, confirmed
from regional_two import archive_rule
from regional_verify import lower


def run():
    start=process_time()
    budget=dict(start=start,cpu_cap=150,lp=0,max_lp=4000)
    keys=[('aquifer','Descalvado','section3.vti/13/172',v) for v in (59,61)]
    cases_by_key={tuple(i):r for *i,r in cases() if tuple(i) in keys}
    raw=assemblies(keys[0],cases_by_key[keys[0]])
    panel=read('reveal-panel.json.gz')
    out=[]
    for key,g in zip(keys,(8,21),strict=True):
        row=cases_by_key[key]
        assert row==cases_by_key[keys[0]]
        loc=MENU[key[-1]]
        cols=condition(row,loc,0)['columns'][g]
        q=row['mass'][loc[0]]
        cuts=challengers(key)
        price={k:Price(row,loc,cuts,v) for k,v in raw.items()}
        item=next(d for d in panel if tuple(d[k] for k in ('panel','source','index','idx'))==key)
        single=next(d['cuts'] for d in item['results'] if d['tails']==[2])
        bounds={str(tails):{k:lower(row,loc,c,v,g,'affine') for k,v in raw.items()}
                for tails,c in [('shared',cuts),('top2',single)]}
        groups=set(pairwise(cols))|{cols}
        pool_bounds={p:{k:pr.score('affine',{g:p}) for k,pr in price.items()} for p in groups}
        _,old=parents()[key[:3]]
        pts=sorted({j*q//16 for j in range(17)}|set(map(int,old[str(key[-1])]['refs'])))
        refs=references(row,loc,pts,budget)
        d=dict(case=key,group=g,lower=bounds,trial_lower=[dict(pool=p,values=v) for p,v in sorted(pool_bounds.items())],attempts=[])
        for pool in sorted(groups,key=lambda p:(pool_bounds[p]['digital'],len(p),p)):
            if min(pool_bounds[pool].values())>LIMIT:
                continue
            for h in (q//4,q//2,3*q//4):
                knots=[0,h,q]
                space=Space(row,loc,knots,'affine',{g:pool})
                weights,score,_=fit(space,refs,budget)
                a=dict(pool=pool,hinge=h,fit=score)
                d['attempts'].append(a)
                ends=space.allocations(weights)
                if score<=LIMIT/UNIT+1e-8:
                    proof=confirmed(row,loc,knots,ends,budget,raw)
                    a['linear']=archive_rule(knots,ends,proof)
                if len(pool)==2 and pool[1]==pool[0]+1:
                    ns,xs=balance(row,loc,[ends[0],ends[-1]],exchange=(g,*pool))
                    proof=confirmed(row,loc,ns,xs,budget,raw)
                    a['balance']=archive_rule(ns,xs,proof)
                if any(a.get(name,{}).get('proof') and max(a[name]['proof']['checked'].values())<=LIMIT
                       for name in ('linear','balance')):
                    break
            else:
                continue
            break
        print(key[-1],g,bounds,[(a['pool'],a['hinge'],[(n,v['proof']['checked'] if v['proof'] else None)
                for n,v in a.items() if n in ('linear','balance')]) for a in d['attempts']],flush=True)
        out.append(d)
    elapsed=process_time()-start
    assert elapsed<=budget['cpu_cap'] and budget['lp']<=budget['max_lp']
    write(HERE/'regional-aquifer.json.gz',dict(rows=out,lp=budget['lp'],cpu=elapsed,solves=2))


if __name__=='__main__':
    run()
