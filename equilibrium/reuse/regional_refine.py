"""Construct and test pressure rules at the surviving regional supports."""
import argparse
from fractions import Fraction as F
from itertools import combinations, pairwise
from pathlib import Path
from time import process_time

from absolute import shares
from affine_panel_check import parents
from affine_transfer import cases
from compromise_verify import ALLOCATION, Q, UNIT
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from read_one_study import write
from regional_fit import Space, fit, references
from regional_price import Price
from regional_study import PRIMARY, assemblies, confirmed


def balance(row,loc,endpoints,span=None,exchange=None):
    q=row['mass'][loc[0]]
    parts=condition(row,loc,0)['columns']
    g,c,d=(loc[0],*parts[loc[0]]) if exchange is None else exchange
    assert d==c+1
    start=sum(map(len,parts[:g]))+parts[g].index(c)
    assert parts[g][parts[g].index(c)+1]==d
    base=[]
    gaps=[]
    capacities=[]
    left,right=map(F,span if span is not None else (0,q))
    assert 0<=left<right<=q
    for s,weights in zip((left,right),endpoints,strict=True):
        x=list(weights)
        capacity=F(x[start]+x[start+1],ALLOCATION)
        capacities.append(capacity)
        x[start],x[start+1]=0,capacity*ALLOCATION
        hits=shares(condition(row,loc,s),x)
        base.append(x)
        gaps.append((hits[d+1]-hits[c])*Q/2)
    knots={left,right}
    for a,b in [gaps,[v-r for v,r in zip(gaps,capacities,strict=True)]]:
        if a*b<0:
            knots.add(left+(right-left)*a/(a-b))
    nodes=sorted(knots)
    ends=[]
    for s in nodes:
        t=(s-left)/(right-left)
        r=(1-t)*capacities[0]+t*capacities[1]
        a=min(r,max(F(0),(1-t)*gaps[0]+t*gaps[1]))
        x=[(1-t)*u+t*v for u,v in zip(*base,strict=True)]
        x[start]=a*ALLOCATION
        x[start+1]=(r-a)*ALLOCATION
        ends.append(x)
    return nodes,ends


def saved_proof(proof):
    if proof is None:
        return None
    return dict(proof,cells=[dict(c,a=str(c['a']),b=str(c['b'])) for c in proof['cells']])


def study(row,loc,raw,pools,kinds,hinge,refs,budget,*,balanced=True):
    q=row['mass'][loc[0]]
    space=Space(row,loc,[0,hinge,q],kinds,pools)
    samples=dict(refs)
    attempts=[]
    for _ in range(5):
        weights,value,_=fit(space,samples,budget)
        a=dict(hinge=hinge,weights=weights,fit=value,n_samples=len(samples))
        attempts.append(a)
        if value>LIMIT/UNIT+1e-8:
            break
        ends=space.allocations(weights)
        pr=confirmed(row,loc,space.knots,ends,budget,raw)
        a['linear_proof']=saved_proof(pr)
        if balanced:
            ns,xs=balance(row,loc,[ends[0],ends[-1]])
            proof=confirmed(row,loc,ns,xs,budget,raw)
            a['balance']=dict(knots=list(map(str,ns)),proof=saved_proof(proof))
        if (pr and max(pr['checked'].values())<=LIMIT):
            break
        if pr is None:
            break
        cells=sorted(pr['cells'],key=lambda c:-max(p['cap'] for p in c['proofs']))
        extra={s for c in cells[:4] for s in (c['a'],(c['a']+c['b'])//2,c['b'])}-samples.keys()
        if not extra:
            break
        samples.update(references(row,loc,sorted(extra),budget))
    return attempts


def run(path):
    primary=read('regional-study.json.gz')
    budget=dict(start=process_time(),lp=0,max_lp=18000-primary['lp']-487,cpu_cap=540-primary['cpu']-10.8)
    row=next(r for *i,r in cases() if tuple(i)==PRIMARY)
    loc=MENU[PRIMARY[-1]]
    cols=condition(row,loc,0)['columns']
    raw=assemblies(PRIMARY,row)
    failure=next(d for d in primary['trials'] if d.get('cuts') and d['kind']=='fixed')
    price={k:Price(row,loc,failure['cuts'],v) for k,v in raw.items()}
    _,parent=parents()[PRIMARY[:3]]
    q=row['mass'][loc[0]]
    pts=sorted({i*q//16 for i in range(17)}|set(map(int,parent[str(PRIMARY[-1])]['refs'])))
    refs=references(row,loc,pts,budget)
    g=loc[0]
    remainder={g:cols[g]}
    affine=study(row,loc,raw,remainder,'affine',q//2,refs,budget)
    print('affine baseline',[(a['fit'],(a.get('linear_proof') or {}).get('checked'),
                              ((a.get('balance') or {}).get('proof') or {}).get('checked')) for a in affine],flush=True)
    partners=[]
    for j,group in enumerate(cols):
        if j==g or len(group)<2 or not row['mass'][j]:
            continue
        both={**remainder,j:group}
        lower={k:p.score('fixed',both) for k,p in price.items()}
        partner=dict(group=j,lower=lower,attempts=[])
        partners.append(partner)
        if min(lower.values())>LIMIT:
            continue
        mode=['fixed']*len(cols)
        mode[j]='affine'
        for hinge in (5901,q//2):
            attempts=study(row,loc,raw,remainder,mode,hinge,refs,budget)
            partner['attempts']+=attempts
            if any(a.get('linear_proof') and max(a['linear_proof']['checked'].values())<=LIMIT for a in attempts):
                break
        print('partner',j,[(a['fit'],(a.get('linear_proof') or {}).get('checked'),
                            ((a.get('balance') or {}).get('proof') or {}).get('checked')) for a in partner['attempts']],flush=True)
    keep={d['group']:d for d in partners if d['attempts']}
    complements={j:{k:p.score('fixed',{g:v for g,v in enumerate(cols) if j!=g}) for k,p in price.items()} for j in keep}
    pairs=[dict(group=j,pool=list(v),lower={k:p.score('fixed',{**remainder,j:v}) for k,p in price.items()})
           for j in keep for v in combinations(cols[j],2)]
    elapsed=process_time()-budget['start']
    assert budget['lp']<=budget['max_lp'] and elapsed<=budget['cpu_cap']
    write(path,dict(case=PRIMARY,affine=affine,partners=partners,complements=complements,pairs=pairs,
                    lp=budget['lp'],cpu=elapsed))
    print('complements',complements,'LP',budget['lp'],'CPU',round(elapsed,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'regional-refine.json.gz')
    run(p.parse_args().out)
