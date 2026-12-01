"""Reprice the Bolstern decisions on all tiles and assemble their outcome table."""
import csv
from fractions import Fraction as F
from math import ceil, floor
from time import process_time

from compromise_verify import UNIT, WEIGHT
from pair_transfer import Independent,N,Plenum
from pressure_gap import HERE,read
from read_one import LIMIT,MENU
from regional_bolstern import tiles
from regional_holdout import Transfer,sources
from regional_joint_check import verify
from regional_local import schedule
from regional_rocks import fields
from regional_summary import check_rule
from regional_transfer_check import competitor_gap
from regional_verify import lower,responding,state_at


def check_costs(row,loc,raw,g,moved,entry,refs):
    chosen=[dict(c,competitor=list(map(F,refs[c['s'],c['k']]['x']))) for c in moved]
    for n,v in raw.items():
        signed=lower(row,loc,chosen,v,g,'affine',signed=True)
        gaps={p:competitor_gap(state_at(row,loc,p[0],v),ref) for p,ref in refs.items()}
        cap=signed+sum(F(c['weight'],WEIGHT)*gaps[c['s'],c['k']] for c in moved)
        assert entry['transfer'][n]==[max(0,floor(UNIT*signed)),max(0,ceil(UNIT*cap))]


def main():
    start=process_time()
    models=sources()
    prices={(r['tile'],r['read']):r for r in read('regional-bolstern.json.gz')['rows']}
    policies={(r['tile'],r['read']):r for r in read('regional-bolstern-policy.json.gz')['rows']}
    engines={'head':Independent(N),'flow':Plenum()}
    table=[]
    for i,y,x,sha,a in tiles():
        row,raw=fields(engines,a)
        for key,src,g,cuts,_ in models:
            rid=key[-1]
            p,d=prices[i,rid],policies[i,rid]
            loc=MENU[rid]
            assert p['sha256']==d['sha256']==sha and p['x']==x and p['y']==y
            moved=Transfer(src,row,loc).cuts(cuts)
            schedules=dict(zip(('matched','uniform'),schedule(rid,row['mass'][loc[0]],moved)))
            refs={(F(e['s']),e['k']):e for e in p['comparators']}
            check_costs(row,loc,raw,g,moved,p,refs)
            levels={}
            out=dict(tile=i,y=y,x=x,sha256=sha,read=rid,
                     transfer_lower=min(b[0] for b in p['transfer'].values()))
            for z in p['arms']:
                group=z['group']
                v=[refs[t] for t in schedules[z['arm']]]
                verify(row,loc,dict(z['proof'],mode='all',group=group,bounds=z['bounds']),v,raw)
                lo=min(b[0] for b in z['bounds'].values())
                hi=max(b[1] for b in z['bounds'].values())
                assert z['status']==('necessary' if lo>LIMIT else 'pair feasible' if hi<=LIMIT else 'unresolved')
                out[z['arm']+'_'+str(group)]=lo
                levels[group]=max(levels.get(group,0),lo)
            af=d.get('affine',{})
            if af.get('status')=='fail':
                assert all(lower(row,loc,af['cuts'],v,range(len(row['mass'])),'affine')==af['lower'][n]>LIMIT
                           for n,v in raw.items())
                for j,b in d['mandatory'].items():
                    named={n:lower(row,loc,af['cuts'],v,int(j),'affine') for n,v in raw.items()}
                    assert named==b['affine']
                    levels[int(j)]=max(levels.get(int(j),0),min(named.values()))
            rule=af.get('rule') if af.get('status')=='pass' else d.get('remote') or d.get('construction',{}).get('rule')
            need=sorted(j for j,b in levels.items() if b>LIMIT)
            out.update(region8_lower=levels.get(8,''),region21_lower=levels.get(21,''),
                       affine_test=af.get('status',''),necessary=' '.join(map(str,need)),upper='',nonlinear='')
            if rule:
                cap=check_rule(row,loc,rule,raw)
                _,bent=responding(row,loc,rule)
                assert cap<=LIMIT and set(need)<=set(bent)
                out.update(upper=cap,nonlinear=' '.join(map(str,bent)),
                           status='affine passes' if not bent else 'one region necessary and sufficient'
                           if len(bent)==1 and need==bent else 'common policy')
            elif d.get('construction',{}).get('status')=='unrestricted failure':
                c=d['construction']
                assert all(lower(row,loc,c['cuts'],v,[],'fixed')==c['lower'][n]>LIMIT for n,v in raw.items())
                out['status']='unrestricted failure'
            else:
                out['status']='unresolved'
            table.append(out)
    assert len(table)==len(prices)==len(policies)==96
    with (HERE/'regional-bolstern.csv').open('w') as stream:
        cols=list(dict.fromkeys(k for row in table for k in row))
        w=csv.DictWriter(stream,fieldnames=cols,lineterminator='\n')
        w.writeheader()
        w.writerows(table)
    print('verified 96 read records, 288 joint tests, CPU',round(process_time()-start,2))


if __name__=='__main__':
    main()
