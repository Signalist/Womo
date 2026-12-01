"""Replay each continuous guarantee using exact arithmetic and no optimizer."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
import json
import sys
from time import process_time

from absolute import shares, tail_costs
from before_read import PUBLIC
from before_read_verify import allocation_point, verify_segment
from compromise_verify import POINT, Q, WEIGHT
from continuum import ceil_units
from grid_cover import coverage, gaps, grid_cap, knot_values, moduli, radius, strength_free_floor
from grid_study import ARMS
from local import M
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition, policies, transport
from read_one_precision import exact_price
from simplex_cover import inputs


def exact_simplex(cells, context=None):
    if context is None:
        row,loc,x=inputs()
        abs_x=raw=None
    else:
        row,loc,abs_x,raw=context
    knots=sorted({v for c in cells for v in (c['a'],c['b'])})
    q=row['mass'][loc[0]]
    assert knots[0]==0 and knots[-1]==q
    slabs=defaultdict(list)
    verified=0
    largest=0
    vertices={}
    def state(s,b):
        if (s,b) not in vertices:
            sub=condition(row,loc,s)
            if abs_x is None:
                hits=shares(sub,x[s])
            else:
                a,z=abs_x
                t=F(s,q)
                hits=[(1-t)*u+t*v for u,v in zip(a,z,strict=True)]
            if raw is not None:
                from reply_unrounded import raw_state
                sub=raw_state(row,loc,s,*raw)[1]
            vertices[s,b]=sub,b,tail_costs([b*u for u in hits])
        return vertices[s,b]
    for cell in cells:
        a,b,l,h=cell['a'],cell['b'],F(cell['lo']),F(cell['hi'])
        assert a<b and 0<=l<h<=1
        slabs[a,b].append((l,h))
        # Enumerate the two wedges independently of the LP constructor.
        tris=[[(a,l),(a,h),(b,h)]] if l==0 else [
            [(a,l),(b,l),(b,h)],[(a,l),(a,h),(b,h)]]
        for tri,duals in zip(tris,cell['triangles'],strict=True):
            assert len(duals)==M
            points=[state(s,beta) for s,beta in tri]
            for k,d in enumerate(duals,1):
                assert len(d['w'])==len(d['t'])==M and sum(d['w'])==k*WEIGHT
                assert all(0<=w<=WEIGHT for w in d['w']) and all(0<=p<POINT for p in d['t'])
                # Independently use exact slopes, grouped minima and intercept.
                weights=[F(w,k*WEIGHT) for w in d['w']]
                anchors=[F(n,POINT) for n in d['t']]
                slopes=[w/(1-u)**2 for w,u in zip(weights,anchors,strict=True)]
                offset=-sum(w*(u/(1-u))**2 for w,u in zip(weights,anchors,strict=True))
                for sub,beta,costs in points:
                    linear=sum(v*w for v,w in zip(sub['background'],slopes,strict=True))
                    linear+=sum(m*min(slopes[c]+slopes[c+1] for c in cols)
                                for m,cols in zip(sub['mass'],sub['columns'],strict=True))
                    verified_cap=ceil_units(costs[k-1]-offset-beta*linear/Q)
                    largest=max(largest,verified_cap)
                    assert d['cap']<=LIMIT
                    if raw is None:
                        assert verified_cap<=d['cap']
                verified+=1
    # A strength split can stop before its neighboring reply interval does.
    for a,b in zip(knots,knots[1:]):
        intervals=[interval for (u,v),band in slabs.items() if u<=a and b<=v for interval in band]
        end=F(0)
        for l,h in sorted(intervals):
            assert l==end
            end=h
        assert end==1
    return verified,largest


def verify_simplex():
    first=read('simplex-39.json.gz')
    second=read('simplex-39-refined.json.gz')
    assert not second['pending']
    assert {(a,b,l,h) for a,b,l,h,*_ in first['pending']}=={
        (c['a'],c['b'],c['lo'],c['hi']) for c in second['cells']}
    return exact_simplex(first['cells']+second['cells'])


def summarize(panel,verify,audit_arm=None):
    inputs=[v for v in read(PUBLIC.name) if v['panel']==panel]
    records=read('grid-'+panel+'.json.gz')
    assert len(records)==(18 if panel=='development' else 15)
    writer=csv.writer(sys.stdout,lineterminator='\n')
    if audit_arm:
        writer.writerow(['panel','source','index','method','verification_cpu_s','proofs_checked'])
    else:
        writer.writerow(['panel','source','index','method','pass','fail','unresolved','LPs',
                         'construction_cpu_s','cover_cpu_s','selection_cpu_s','proof_bytes','priced_result',
                         'priced_ideal_min_knots'])
    for case,rec in zip(inputs,records,strict=True):
        row,cert=case['row'],case['coarse']
        assert all(case[k]==rec[k] for k in ('panel','source','index'))
        assert rec['priced']==policies(row,cert['joint'])['priced'] and len(rec['locations'])==len(MENU)
        tick=process_time()
        checked=0
        for idx,result in enumerate(rec['locations']):
            if not verify:
                continue
            query=MENU[idx]
            q=row['mass'][query[0]]
            proof=result['proof']
            if audit_arm and result['outcome'][audit_arm]['status']=='unresolved':
                continue
            checked+=1
            if not audit_arm or (audit_arm!='segments' and result['outcome'][audit_arm]['status']=='pass'):
                reply,bd=moduli(row,query)
                assert result['ideal_minimum']==strength_free_floor(q,reply)
            if 'counterexample' in proof:
                d=proof['counterexample']
                sub=condition(row,query,d['reply'])
                m,b=[[F(v,Q) for v in sub[k]] for k in ('mass','background')]
                choices=[(cert,query,None)]
                if d['ref'] is not None:
                    choices.append((d['ref'],None,d.get('extra')))
                assert any(exact_price(sub,m,b,c,loc,extra=ext)[0]>=d['lower']>LIMIT for c,loc,ext in choices)
            for arm in ([audit_arm] if audit_arm else ARMS):
                status=result['outcome'][arm]['status']
                if status=='fail':
                    assert 'counterexample' in proof
                if status!='pass':
                    continue
                d=proof[arm]
                if arm=='segments':
                    nodes={int(s):allocation_point(row,cert,query,int(s),ref) for s,ref in d['refs'].items()}
                    for a,b,cap in d['cover']:
                        assert 0<=a<=b<=q and verify_segment((nodes[a],nodes[b]))==cap<=LIMIT
                    assert coverage([(a,b) for a,b,_ in d['cover']],q)
                else:
                    intervals=[]
                    for v in d['cover']:
                        s=v['s']
                        sub=condition(row,query,s)
                        ref=d['refs'][str(s)] if v['fresh'] else cert
                        x=ref['joint']['x']
                        if not v['fresh']:
                            x=transport(x,query,sub['mass'][query[0]])
                        u,l=knot_values(sub,x,ref['individual'])
                        caps=grid_cap(u,l,bd) if arm=='grid' else gaps(u,l,1,1)
                        r=radius(caps,reply,q)
                        assert r==F(v['r'])
                        intervals.append((s-r,s+r))
                    assert coverage(intervals,q)
        if audit_arm:
            writer.writerow([panel,rec['source'],rec['index'],audit_arm,round(process_time()-tick,6),checked])
            continue
        for arm in ARMS:
            entries=[v['outcome'][arm] for v in rec['locations']]
            counts=Counter(v['status'] for v in entries)
            encoded=0
            for v in rec['locations']:
                if v['outcome'][arm]['status']=='unresolved':
                    continue
                d=v['proof'].get('counterexample') or v['proof'][arm]
                encoded+=len(json.dumps(d,separators=(',',':')).encode())
            selected=rec['locations'][rec['priced']]
            writer.writerow([panel,rec['source'],rec['index'],arm,*(counts[k] for k in ('pass','fail','unresolved')),
                sum(v['lp'] for v in entries),round(sum(v['seconds'] for v in entries),6),
                round(sum(v['check_seconds'] for v in entries),6),round(rec['select_seconds'],6),encoded,
                selected['outcome'][arm]['status'],selected['ideal_minimum']])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=['development','reservoir','simplex'])
    p.add_argument('--verify',action='store_true')
    p.add_argument('--audit-arm',choices=ARMS)
    args=p.parse_args()
    start=process_time()
    if args.panel=='simplex':
        print('verified simplex/tail bounds',verify_simplex())
    else:
        summarize(args.panel,args.verify or bool(args.audit_arm),args.audit_arm)
    print('CPU',round(process_time()-start,3),file=sys.stderr)
