"""Finish the affine comparison and price its certificates on both Darcy assemblies."""
import argparse
import csv
from fractions import Fraction as F
import sys
from time import process_time

from absolute import shares, tail_costs
from affine_recheck import check
from affine_reply import synthesize
from affine_transfer import cases
from aquifer_study import OUTPUT as AQU
from before_read import PROOF, PUBLIC
from before_read_verify import verify_segment
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition, state
from read_one_precision import native
from read_one_study import write
from reply_unrounded import Independent, N, Plenum, cases as fields, raw_state, real_shares
from fixed_geometry import nominal_field

HALF=HERE/'affine-panel.json.gz'
OUT=HERE/'affine-panel-strong.json.gz'


def parents():
    result={}
    for base,proof in zip(read(PUBLIC.name),read(PROOF.name),strict=True):
        if base['panel']=='reservoir':
            result['reservoir',base['source'],str(base['index'])]=(base['coarse'],proof['locations'])
    for rec in read(AQU.name):
        if rec['guarantees']:
            key='aquifer',rec['site'],f"{rec['face']}/{rec['z']}/{rec['x']}"
            result[key]=rec['coarse'],rec['guarantees']
    return result


def upper(row,loc,ends,parent,proof,raw=None):
    assert proof['status']=='pass'
    q=row['mass'][loc[0]]
    zs=[]
    for s,x in zip((0,q),ends,strict=True):
        sub=condition(row,loc,s)
        if raw is None:
            zs.append(shares(sub,x))
        else:
            _,_,m,b=raw_state(row,loc,s,*raw)
            zs.append(real_shares(sub,m,b,x))
    nodes={}
    for key,reference in proof['refs'].items():
        s=int(key)
        t=F(s,q)
        y=[(1-t)*a+t*b for a,b in zip(*zs,strict=True)]
        sub=condition(row,loc,s) if raw is None else raw_state(row,loc,s,*raw)[1]
        nodes[s]=sub,tail_costs(y),(reference or parent)['individual']
    return max(verify_segment((nodes[a],nodes[b])) for a,b,_ in proof['intervals'])


def extend():
    start=process_time()
    inputs={(p,n,i,j):row for p,n,i,j,row in cases()}
    result=[]
    lps=0
    for r in read(HALF.name):
        if r['lower']>LIMIT:
            continue
        key=r['panel'],r['source'],r['index'],r['idx']
        assert lps+205<=3000 and process_time()-start<240
        run=synthesize(inputs[key],MENU[r['idx']],(F(1),),4,40)
        result.append(dict(panel=key[0],source=key[1],index=key[2],idx=key[3],**run))
        write(OUT,result)
        lps+=run['reference_lps']+run['master_lps']
    print('extra locations',len(result),'LPs',lps,'CPU',round(process_time()-start,3))


def verify(raw_fields):
    start=process_time()
    parent=parents()
    key=lambda r:(r['panel'],r['source'],r['index'],r['idx'])
    halves={key(r):r for r in read(HALF.name)}
    strong={key(r):r for r in read(OUT.name)}
    assert set(strong)=={k for k,r in halves.items() if r['lower']<=LIMIT}
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['panel','source','record','location','assembly','half_lower','strong_lower',
                     'best_tested_affine_upper','affine_decision'])
    def verify_row(k,row,engine,raw):
        half=halves[k]
        vals=[]
        records=[(F(1,2),half)]
        if k in strong:
            records.append((F(1),strong[k]))
        for beta,r in records:
            assert all(F(c['beta'])==beta for c in r['cuts'])
            n=check(row,MENU[k[-1]],r['cuts'],beta,raw) if r['cuts'] else 0
            if raw is None:
                assert n==r['lower']
            assert (n>LIMIT)==(r['lower']>LIMIT)
            vals.append(n)
        caps=[]
        if k in strong:
            base,locs=parent[k[:3]]
            caps=[upper(row,MENU[k[-1]],r['endpoints'],base,locs[str(k[-1])],raw) for _,r in records]
        lo=max(vals)
        assert not caps or lo<=min(caps)
        verdict='excluded' if lo>LIMIT else ('affine_suffices' if caps and min(caps)<=LIMIT else 'undetermined')
        writer.writerow([*k,engine,vals[0],vals[1] if len(vals)>1 else '',min(caps) if caps else '',verdict])
        return verdict
    checked={}
    for p,n,i,j,row in cases():
        k=p,n,i,j
        if k in halves:
            checked[k]=verify_row(k,row,'digital',None)
    calls=0
    if raw_fields:
        for p,n,i,mat,row,*_ in fields():
            relevant=[k for k in halves if k[:3]==(p,n,i)]
            if not relevant:
                continue
            for engine,solver in [('head',Independent(N)),('flow',Plenum())]:
                _,f=nominal_field(solver,mat)
                calls+=1
                assert all(row[v]==state(f)[v] for v in ('mass','background'))
                raw=native(f,None)
                for k in relevant:
                    assert verify_row(k,row,engine,raw)==checked[k]
    print('checked',len(checked),'nominal solves',calls,'CPU',round(process_time()-start,3),file=sys.stderr)
    assert len(checked)==28 and calls<=56


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['extend','verify'])
    p.add_argument('--raw',action='store_true')
    args=p.parse_args()
    if args.mode=='extend':
        extend()
    else:
        verify(args.raw)
