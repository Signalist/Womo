"""Separate objective disclosure from the physical need for a named regional bend."""
import csv
from fractions import Fraction
from math import ceil,floor
from time import perf_counter,process_time

from pair_transfer import Independent,N,Plenum
from pressure_gap import HERE,UNIT,read
from read_one import LIMIT,MENU,condition
from read_one_study import write
from regional_bolstern import tiles as bolstern
from regional_fit import Space,fit,references
from regional_holdout import sources,tiles as herten
from regional_rocks import fields,test
from regional_study import assemblies,confirmed
from regional_two import archive_rule
from regional_verify import lower


def records():
    models=sources()
    raw=assemblies(models[0][0],models[0][1])
    known=read('regional-aquifer.json.gz')['rows']
    for (key,row,g,cuts,policy),prior in zip(models,known,strict=True):
        certified=min(prior['lower']['shared'].values())
        assert certified>LIMIT and max(policy['proof']['checked'].values())<=LIMIT
        yield ('Descalvado',key[2],key[-1]),row,raw,g,certified
    engines={'head':Independent(N),'flow':Plenum()}
    for site,iterator,file in [('Herten',herten,'regional-feasibility.csv'),('Bolstern',bolstern,'regional-bolstern.csv')]:
        with (HERE/file).open() as f:
            table=list(csv.DictReader(f))
        for tile in iterator():
            digest,a=tile[-2:]
            chosen=[r for r in table if r['sha256']==digest and (site=='Herten' or r['necessary'])]
            if not chosen:
                continue
            row,raw=fields(engines,a)
            for r in chosen:
                rid=int(r['read'])
                assert int(r['upper'] if site=='Bolstern' else r['common_upper'])<=LIMIT
                g=21 if site=='Herten' else int(r['necessary'])
                bound=int(r['affine_lower'] if site=='Herten' else r[f'region{g}_lower'])
                assert bound>LIMIT
                yield (site,digest,rid),row,raw,g,bound


def arm(row,loc,raw,g,k,base,budget):
    trials=[]
    direct=test(row,loc,raw,base,budget,'affine',(k,))
    if direct['status']=='pass':
        return dict(status='global affine',rule=direct['rule'])
    def excluded(cuts):
        if cuts:
            bounds={n:lower(row,loc,cuts,v,g,'affine') for n,v in raw.items()}
            if min(bounds.values())>LIMIT:
                return dict(status='named bend',cuts=cuts,lower=bounds)
    result=excluded(direct.get('cuts'))
    if result:
        return result
    refs={s:{k:values[k]} for s,values in base.items()}
    pools={j:c for j,c in enumerate(condition(row,loc,0)['columns'])
           if j!=g and len(c)>1 and row['mass'][j]}
    q=row['mass'][loc[0]]
    for step in range(4):
        knots=sorted(refs)
        space=Space(row,loc,knots,'affine',pools)
        weights,value,_=fit(space,refs,budget)
        proof=None
        if value<=LIMIT/UNIT+1e-8:
            ends=space.allocations(weights)
            proof=confirmed(row,loc,knots,ends,budget,raw,depth=4,tails=(k,))
            if proof and max(proof['checked'].values())<=LIMIT:
                return dict(status='named affine',rule=archive_rule(knots,ends,proof))
        _,_,cuts=fit(space,refs,budget,unrestricted_knots=True)
        result=excluded(cuts)
        if result:
            return result
        worst=sorted((proof or {}).get('cells',[]),key=lambda c:-max(p['cap'] for p in c['proofs']))[:4]
        extra={i for c in worst for v in (c['a'],Fraction(c['a']+c['b'],2),c['b']) for i in (ceil(v),floor(v))}-refs.keys()
        if not extra:
            extra={q*j//32 for j in range(33)}-refs.keys()
        trials.append(dict(fit=value,samples=knots))
        if not extra or 2*len(extra)+budget['lp']>=budget['max_lp']:
            break
        refs.update({s:{k:v[k]} for s,v in references(row,loc,sorted(extra),budget).items()})
    return dict(status='unresolved',trials=trials)


def main():
    start,wall=process_time(),perf_counter()
    rows=[]
    total=0
    for key,row,raw,g,bound in records():
        loc=MENU[key[-1]]
        q=row['mass'][loc[0]]
        budget=dict(start=start,cpu_cap=2000,lp=0,max_lp=min(1100,70000-total))
        base=references(row,loc,sorted({j*q//16 for j in range(17)}),budget)
        arms=[]
        for k in (1,2):
            budget['max_lp']=min(550*k,70000-total)
            try:
                arms.append(arm(row,loc,raw,g,k,base,budget))
            except TimeoutError:
                arms.append(dict(status='unresolved',reason='budget'))
        rows.append(dict(key=key,group=g,shared_lower=bound,arms=arms,lp=budget['lp']))
        total+=budget['lp']
        assert budget['lp']<=1100 and total<=70000
        print(len(rows),key[0],key[-1],*(a['status'] for a in arms),budget['lp'],flush=True)
    assert len(rows)==66 and process_time()-start<2000
    write(HERE/'regional-disclosure.json.gz',dict(rows=rows,lp=total,cpu=process_time()-start,wall=perf_counter()-wall))


if __name__=='__main__':
    main()
