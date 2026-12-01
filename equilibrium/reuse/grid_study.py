"""Matched-cost reply certification from the public record alone."""
import argparse
from collections import Counter
from pathlib import Path
from time import process_time

from before_read import Location, PUBLIC, interval_cap
from grid_cover import coverage, gaps, grid_cap, knot_values, moduli, radius, strength_free_floor
from pressure_gap import read
from read_one import LIMIT, MENU, condition, policies, transport
from read_one_study import write

ARMS = ('grid','all_strength','segments')
MAX_LP = 800
MAX_SECONDS = 15


def proposals(q):
    points = []
    for n in (1,2,4,8,16):
        points.extend(i*q//n for i in range(n+1) if i*q//n not in points)
    return points


def study(row,cert,idx):
    start=process_time()
    budget=dict(lp=0,start=start,cpu_cap=MAX_SECONDS,lp_cap=MAX_LP)
    loc=Location(row,cert,idx,budget)
    q=loc.mass
    knots=proposals(q)
    used,checks={},{}
    clocks=dict.fromkeys(ARMS,0.)
    outcome={}
    covers={a:[] for a in ARMS[:2]}
    witnesses={a:{} for a in ARMS[:2]}
    shared=0.
    tick=process_time()
    derivative,bd=moduli(row,loc.query)
    setup=process_time()-tick
    clocks['grid']=clocks['all_strength']=setup
    floor=strength_free_floor(q,derivative)
    details={}
    def finish(arm,status,proof):
        outcome[arm]=dict(status=status,lp=budget['lp'],knots=len(loc.points),
                          seconds=shared+clocks[arm],check_seconds=clocks[arm])
        details[arm]=proof
    def stop_with_failure(proof):
        for arm in ARMS:
            assert arm not in outcome or outcome[arm]['status']!='pass'
            if arm not in outcome:
                finish(arm,'fail',None)
        details['counterexample']=proof
    for s in knots[:5]:
        tick=process_time()
        lower,_=loc.point(s,False)
        shared+=process_time()-tick
        if lower>LIMIT:
            stop_with_failure(loc.failure(s))
            return outcome,details,floor
    sharpened=0
    for s in knots:
        if not any(a not in outcome and shared+clocks[a]<MAX_SECONDS for a in ARMS):
            break
        tick=process_time()
        # The physical time counted in the common oracle excludes competing cover checks.
        budget['start']=tick-shared
        low,high=loc.point(s,True)
        failure=loc.failure(s) if low>LIMIT else None
        if failure is None and high>LIMIT and sharpened<2:
            sharpened+=1
            failure=loc.sharpen_failure(s)
        shared+=process_time()-tick
        if failure:
            stop_with_failure(failure)
            break
        sub=condition(row,loc.query,s)
        parent_x=transport(cert['joint']['x'],loc.query,sub['mass'][loc.query[0]])
        ref=loc.points[s][1]
        used[s]=ref
        for arm in ARMS:
            if arm not in outcome and shared+clocks[arm]>=MAX_SECONDS:
                finish(arm,'unresolved',dict(reason='time'))
        generic=[a for a in ARMS[:2] if a not in outcome]
        if generic and floor<=len(knots):
            # Both covers may take the better radius from either common witness.
            # Each radius uses one allocation across all k and all strengths.
            for fresh in (False,True):
                if fresh and ref is None:
                    continue
                x=ref['joint']['x'] if fresh else parent_x
                dual=(ref if fresh else cert)['individual']
                tick=process_time()
                y,v=knot_values(sub,x,dual)
                common_time=process_time()-tick
                for arm in generic:
                    tick=process_time()
                    cap=grid_cap(y,v,bd) if arm=='grid' else gaps(y,v,1,1)
                    r=radius(cap,derivative,q)
                    clocks[arm]+=common_time+process_time()-tick
                    if r is not None:
                        covers[arm].append((s-r,s+r))
                        witnesses[arm][s,fresh]=dict(s=s,fresh=fresh,r=str(r))
            for arm in generic:
                tick=process_time()
                passed=coverage(covers[arm],q)
                clocks[arm]+=process_time()-tick
                if passed:
                    proof=list(witnesses[arm].values())
                    finish(arm,'pass',dict(cover=proof,refs={k:used[k] for k in {v['s'] for v in proof if v['fresh']}}))
        if 'segments' not in outcome and len(used)>=2:
            tick=process_time()
            ordered=sorted(used)
            for a,b in zip(ordered,ordered[1:]):
                if (a,b) not in checks:
                    checks[a,b]=interval_cap(loc.node(a),loc.node(b))
            # Retain previously valid long segments even after adding knots inside.
            accepted=[(a,b) for (a,b),v in checks.items() if v<=LIMIT]
            passed=coverage(accepted,q)
            clocks['segments']+=process_time()-tick
            if passed:
                chain=[]
                end=0
                while end<q:
                    a,b=max(((i,j) for i,j in accepted if i<=end<j),key=lambda p:p[1])
                    chain.append([a,b,checks[a,b]])
                    end=b
                used_keys=sorted({v for a,b,_ in chain for v in (a,b)})
                finish('segments','pass',dict(cover=chain,refs={s:used[s] for s in used_keys}))
        if len(outcome)==len(ARMS):
            break
    for arm in ARMS:
        if arm not in outcome:
            finish(arm,'unresolved',dict(reason='budget',sampled=sorted(used)))
    return outcome,details,floor


def run(panel,out,pilot):
    rows=[v for v in read(PUBLIC.name) if v['panel']==panel]
    if pilot:
        rows=rows[:1]
    output=[]
    start=process_time()
    total=0
    for case in rows:
        tick=process_time()
        priced=policies(case['row'],case['coarse']['joint'])['priced']
        pick=process_time()-tick
        items=[]
        for idx in range(len(MENU)):
            if total+MAX_LP>100000 or process_time()-start>1480:
                raise RuntimeError('panel budget exhausted before next location')
            o,d,f=study(case['row'],case['coarse'],idx)
            total+=max(x['lp'] for x in o.values())
            items.append(dict(outcome=o,proof=d,ideal_minimum=f))
        output.append(dict(panel=panel,source=case['source'],index=case['index'],priced=priced,
                           select_seconds=pick,locations=items))
        write(out,output)
        print(case['source'],case['index'],[dict(Counter(i['outcome'][a]['status'] for i in items)) for a in ARMS],
              'LP',total,'cpu',round(process_time()-start,2),flush=True)
    assert len(output)==(1 if pilot else (18 if panel=='development' else 15))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel',choices=['development','reservoir'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    run(args.panel,args.out,args.pilot)
