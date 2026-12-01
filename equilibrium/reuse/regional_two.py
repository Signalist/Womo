"""Test whether the two individually necessary regions suffice on the full SPE10 interface."""
from fractions import Fraction as F
from itertools import pairwise
from math import ceil, floor
from time import process_time

from affine_panel_check import parents
from affine_transfer import cases
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from read_one_study import write
from regional_fit import Space, fit, references
from regional_price import Price
from regional_refine import balance, saved_proof
from regional_study import PRIMARY, assemblies, confirmed


def balanced_rule(row,loc,knots,endpoints):
    nodes,values=[],[]
    for i,span in enumerate(pairwise(knots)):
        ns,xs=balance(row,loc,endpoints[i:i+2],span)
        if i:
            assert ns[0]==nodes[-1] and xs[0]==values[-1]
        nodes.extend(ns[bool(i):])
        values.extend(xs[bool(i):])
    return nodes,values


def archive_rule(nodes,ends,proof):
    return dict(knots=list(map(str,nodes)),endpoints=[[str(x) for x in v] for v in ends],
                proof=saved_proof(proof))


def investigate(row,loc,raw,refs,budget,second,pool,internal):
    q=row['mass'][loc[0]]
    cols=condition(row,loc,0)['columns']
    pools={loc[0]:cols[loc[0]]}
    kinds=['fixed']*len(cols)
    if pool:
        pools[second]=pool
    else:
        kinds[second]='affine'
    attempts=[]
    for _ in range(5):
        knots=sorted(refs)
        background=knots if internal is None else [0,*internal,q]
        space=Space(row,loc,knots,kinds,pools)
        if pool:
            space.interpolate_pool(second,background)
        weights,score,_=fit(space,refs,budget)
        ends=space.allocations(weights)
        nodes,policy=balanced_rule(row,loc,background,[ends[knots.index(v)] for v in background])
        proof=confirmed(row,loc,nodes,policy,budget,raw)
        attempts.append(dict(fit=score,samples=knots,rule=archive_rule(nodes,policy,proof)))
        if proof is None or max(proof['checked'].values())<=LIMIT:
            break
        bad=[c for c in proof['cells'] if max(p['cap'] for p in c['proofs'])>LIMIT]
        worst=sorted(bad,key=lambda c:-max(p['cap'] for p in c['proofs']))[:4]
        extra={n for c in worst for x in (c['a'],(c['a']+c['b'])/2,c['b'])
               for n in (floor(x),ceil(x))}-refs.keys()
        if not extra:
            break
        refs.update(references(row,loc,sorted(extra),budget))
    return dict(second=second,pool=list(pool),internal=internal,attempts=attempts)


def run():
    primary,refined=[read(name+'.json.gz') for name in ('regional-study','regional-refine')]
    spent=primary['lp']+refined['lp']+487
    cpu=primary['cpu']+refined['cpu']+10.8
    budget=dict(start=process_time(),lp=0,max_lp=18000-spent,cpu_cap=540-cpu)
    row=next(r for *ident,r in cases() if tuple(ident)==PRIMARY)
    loc=MENU[PRIMARY[-1]]
    raw=assemblies(PRIMARY,row)
    q=row['mass'][loc[0]]
    cols=condition(row,loc,0)['columns']
    _,parent=parents()[PRIMARY[:3]]
    pts=sorted({i*q//16 for i in range(17)}|set(map(int,parent[str(PRIMARY[-1])]['refs'])))
    refs=references(row,loc,pts,budget)
    second,=map(int,refined['complements'])
    both={g:cols[g] for g in (loc[0],second)}
    space=Space(row,loc,pts,'fixed',both)
    _,sample,cuts=fit(space,refs,budget,unrestricted_knots=True)
    lower={k:Price(row,loc,cuts,v).score('fixed',both) if cuts else 0 for k,v in raw.items()}
    extra={}
    if min(lower.values())>LIMIT:
        for g in range(len(cols)):
            allowed={j:c for j,c in enumerate(cols) if g!=j}
            extra[g]={k:Price(row,loc,cuts,v).score('fixed',allowed) for k,v in raw.items()}
    tries=[]
    if min(lower.values())<=LIMIT:
        pair,=[tuple(p['pool']) for p in refined['pairs'] if p['group']==second and min(p['lower'].values())<=LIMIT]
        settings=[((),[])]+[(p,[h]) for p in (pair,cols[second]) for h in (5901,q//2)]
        settings.append((cols[second],None))
        for pool,internal in settings:
            d=investigate(row,loc,raw,refs,budget,second,pool,internal)
            tries.append(d)
            checked=[(a['rule']['proof'] or {}).get('checked') for a in d['attempts']]
            print(pool,internal,checked,flush=True)
            if any(c and max(c.values())<=LIMIT for c in checked):
                break
    elapsed=process_time()-budget['start']
    assert budget['lp']<=budget['max_lp'] and elapsed<=budget['cpu_cap']
    data=dict(case=PRIMARY,cuts=cuts,sample_fit=sample,lower=lower,third_bounds=extra,
              trials=tries,lp=budget['lp'],cpu=elapsed,solves=2)
    write(HERE/'regional-two.json.gz',data)
    print('two unrestricted',lower,'LPs',budget['lp'],'CPU',round(elapsed,3),flush=True)


if __name__=='__main__':
    run()
