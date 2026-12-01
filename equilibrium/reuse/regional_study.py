"""Classify regional policy support on the original layer-24 observation."""
import argparse
from itertools import pairwise
from pathlib import Path
from time import process_time

from affine_panel_check import parents
from affine_transfer import cases
from fixed_geometry import nominal_field
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition, state
from read_one_precision import native
from read_one_study import write
from regional_fit import Space, fit, references
from regional_price import Price, challengers
from reply_unrounded import Independent, N, Plenum, cases as materials
from reveal import cover
from reveal_check import verify_rule

PRIMARY=('reservoir','Tarbert','24',41)


def assemblies(key,row):
    mat=next(a for p,src,i,a,*_ in materials() if (p,src,i)==key[:3])
    raw={'digital':None}
    for name,engine in [('head',Independent(N)),('flow',Plenum())]:
        field=nominal_field(engine,mat)[1]
        model=state(field)
        assert all(model[k]==row[k] for k in ('mass','background'))
        raw[name]=native(field,None)
    return raw


def confirmed(row,loc,knots,ends,budget,raw,depth=7,tails=(1,2)):
    cells=[]
    for j,(a,b) in enumerate(pairwise(knots)):
        segment=cover(row,loc,ends[j:j+2],tails,budget,LIMIT,depth,span=(a,b))
        if segment is None:
            return None
        cells.extend(segment)
    rule=dict(knots=knots,endpoints=ends,tails=list(tails),cells=cells,
              upper=max(p['cap'] for cell in cells for p in cell['proofs']))
    caps={name:verify_rule(row,loc,rule,record)[1] for name,record in raw.items()}
    return dict(cells=cells,upper=rule['upper'],checked=caps)


def run(path):
    budget=dict(start=process_time(),lp=0,max_lp=18000,cpu_cap=540)
    row=next(r for *ident,r in cases() if tuple(ident)==PRIMARY)
    loc=MENU[PRIMARY[-1]]
    q=row['mass'][loc[0]]
    cols=condition(row,loc,0)['columns']
    raw=assemblies(PRIMARY,row)
    cuts=challengers(PRIMARY)
    prices={name:Price(row,loc,cuts,field) for name,field in raw.items()}
    _,old=parents()[PRIMARY[:3]]
    previous=sorted(map(int,old[str(PRIMARY[-1])]['refs']))
    positions=sorted(set(previous)|{i*q//16 for i in range(17)})
    ref=references(row,loc,positions,budget)
    trials=[]
    for kind in ('affine','fixed'):
        ordered=prices['digital'].catalogue(kind)[1]
        for (g,pool),_ in sorted(ordered.items(),key=lambda v:(v[1],v[0])):
            pools={g:pool}
            lower={n:p.score(kind,pools) for n,p in prices.items()}
            trial=dict(kind=kind,pools=[[g,list(pool)]],lower=lower,attempts=[])
            trials.append(trial)
            if min(lower.values())>LIMIT:
                trial['status']='fail'
                continue
            trial['status']='unresolved'
            assert 5901 in previous and q == 23607
            for hinge in [5901,q//2]:
                knots=[0,hinge,q]
                space=Space(row,loc,knots,kind,pools)
                weights,value,_=fit(space,ref,budget)
                attempt=dict(knots=knots,weights=weights,sample_fit=value)
                trial['attempts'].append(attempt)
                if value<=LIMIT/10**12+1e-8:
                    proof=confirmed(row,loc,knots,space.allocations(weights),budget,raw)
                    attempt['proof']=proof
                    if proof and max(proof['checked'].values())<=LIMIT:
                        trial['status']='pass'
                        break
            if trial['status']=='unresolved':
                space=Space(row,loc,positions,kind,pools)
                weights,value,additional=fit(space,ref,budget,unrestricted_knots=True)
                trial['arbitrary_sample_fit']=value
                if additional:
                    trial['cuts']=additional
                    levels={name:Price(row,loc,additional,field).score(kind,pools) for name,field in raw.items()}
                    trial['lower']={name:max(levels[name],lower[name]) for name in levels}
                    if min(trial['lower'].values())>LIMIT:
                        trial['status']='fail'
            print(kind,g,pool,trial['status'],[a['sample_fit'] for a in trial['attempts']],
                  trial.get('arbitrary_sample_fit'),budget['lp'],flush=True)
    rest={g:v for g,v in enumerate(cols) if g!=loc[0] and len(v)>1}
    complement={kind:{n:p.score(kind,rest) for n,p in prices.items()} for kind in ('affine','fixed')}
    elapsed=process_time()-budget['start']
    assert elapsed<=budget['cpu_cap'] and budget['lp']<=budget['max_lp']
    write(path,dict(case=PRIMARY,cuts=cuts,trials=trials,complement=complement,
                    lp=budget['lp'],cpu=elapsed))
    print('other regions unrestricted',complement,'CPU',elapsed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'regional-study.json.gz')
    run(p.parse_args().out)
