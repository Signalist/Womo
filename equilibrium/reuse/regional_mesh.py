"""Test pressure-policy localization while refining only the Darcy PDE mesh."""
from time import perf_counter,process_time

import numpy as np

from aquifer_sources import windows
from fixed_geometry import nominal_field
from pair_transfer import Independent,N,Plenum
from pressure_gap import HERE,read
from read_one import LIMIT,MENU,condition,state
from read_one_precision import native
from read_one_study import write
from regional_bolstern import tiles
from regional_bolstern_policy import remote
from regional_disclosure import arm
from regional_feasibility import investigate
from regional_fit import Space,fit,references
from regional_holdout import sources
from regional_rocks import mandatory,test
from regional_verify import lower


def materials():
    source=next(a for site,face,z,x,a in windows()
                if (site,face,z,x)==('Descalvado','section3.vti',13,172))
    yield 'Descalvado',source/np.sqrt(source.min()*source.max())
    i,_,_,sha,a=list(tiles())[-1]
    assert i==47 and sha=='6d7d06051f03166eb1093cd2027576a94d02f49e810d9b017935924e6f165faf'
    yield 'Bolstern',a


def refined(material,factor):
    n=N*factor
    coefficients=np.repeat(np.repeat(material,factor,axis=0),factor,axis=1)
    raw={'digital':None}
    pressures={}
    rows=[]
    for name,engine in [('head',Independent(n)),('flow',Plenum(n))]:
        p,energy=nominal_field(engine,coefficients)
        coarse=energy.reshape(N,factor,N,factor).sum(axis=(1,3))
        assert abs(coarse.sum()-1)<1e-8
        rows.append(state(coarse))
        raw[name]=native(coarse,None)
        pressures[name]=p
    assert all(rows[0][k]==rows[1][k] for k in ('mass','background'))
    np.testing.assert_allclose(pressures['flow'],pressures['head'],rtol=1e-8,atol=0)
    return rows[0],raw,pressures


def common(row,loc,g,rid,raw,refs,budget):
    full=test(row,loc,raw,refs,budget,'affine',(1,2))
    out=dict(full=full,other=[],status='open')
    if full['status']=='pass':
        out['status']='affine'
        return out
    cuts=full.get('cuts',[])
    if cuts:
        named=mandatory(row,loc,cuts,raw)
        out['other']=[j for j,b in named.items() if j!=g and min(b['affine'].values())>LIMIT]
    bound={n:lower(row,loc,cuts,v,g,'affine') for n,v in raw.items()}
    if min(bound.values())<=LIMIT:
        pools={j:c for j,c in enumerate(condition(row,loc,0)['columns']) if j!=g and len(c)>1 and row['mass'][j]}
        model=Space(row,loc,sorted(refs),'affine',pools)
        _,_,more=fit(model,refs,budget,unrestricted_knots=True)
        levels={n:lower(row,loc,more,v,g,'affine') for n,v in raw.items()}
        if min(levels.values())>min(bound.values()):
            cuts,bound=more,levels
    out.update(lower=bound,cuts=cuts)
    if g==8:
        rule=remote(row,loc,raw,refs,budget)
    else:
        local=dict(budget,lp=0)
        result=investigate(row,raw,rid,local)
        budget['lp']+=local['lp']
        rule=result.get('rule')
    if rule:
        out['rule']=rule
    return out


def main():
    begin,wall=process_time(),perf_counter()
    rows=[]
    saved=sources()[0][1]
    for site,a in materials():
        base,_,p0=refined(a,1)
        if site=='Descalvado':
            assert all(base[k]==saved[k] for k in ('mass','background'))
        else:
            from regional_rocks import fields
            original,_=fields({'head':Independent(N),'flow':Plenum()},a)
            assert all(base[k]==original[k] for k in ('mass','background'))
        for factor in (2,4):
            row,raw,pressures=refined(a,factor)
            for rid,g in [(59,8),(61,21)]:
                loc=MENU[rid]
                q=row['mass'][loc[0]]
                budget=dict(start=begin,cpu_cap=900,lp=0,max_lp=1600)
                refs=references(row,loc,sorted({q*j//16 for j in range(17)}),budget)
                result=common(row,loc,g,rid,raw,refs,budget)
                singles=[]
                for k in (1,2):
                    if result['status']=='affine':
                        singles.append(dict(status='global affine',reuse_common=True))
                        continue
                    budget['max_lp']=1600+1200*k
                    try:
                        singles.append(arm(row,loc,raw,g,k,refs,budget))
                    except TimeoutError:
                        singles.append(dict(status='unresolved'))
                change=sum(abs(x-y) for key in ('mass','background') for x,y in zip(row[key],base[key]))
                rows.append(dict(site=site,grid=factor*N,read=rid,group=g,pressure=pressures,original_pressure=p0,
                                 change_l1_units=change,common=result,singles=singles,lp=budget['lp']))
                print(site,factor,rid,result['full']['status'],result.get('lower'),bool(result.get('rule')),
                      [s['status'] for s in singles],budget['lp'],flush=True)
                assert budget['lp']<=4000
    assert sum(r['lp'] for r in rows)<=30000 and process_time()-begin<=900
    write(HERE/'regional-mesh.json.gz',dict(rows=rows,cpu=process_time()-begin,wall=perf_counter()-wall))


if __name__=='__main__':
    main()
