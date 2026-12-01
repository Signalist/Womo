"""Check reply certificates on layer 39 and the two outcrops without solving an LP."""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
from itertools import product
import sys

import numpy as np

from absolute import shares, tail_costs
from aquifer_study import OUTPUT
from before_read import PROOF, prefixes
from before_read_verify import allocation_point, verify_segment
from compromise_verify import POINT, Q, WEIGHT, weights
from continuum import ceil_units, concave_slopes
from local import M, support
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition, label, price
from reply_precision import FILE, LOW_BETA, source


def check_last():
    row,_,loc = source()
    data = read(FILE.name)
    assert not data['unresolved']
    knots={}
    for key,rec in data['knots'].items():
        s=int(key)
        sub=condition(row,loc,s)
        knots[s] = sub,shares(sub,rec['x']),rec
    def risk(y,beta):
        return tail_costs([v*beta for v in y])
    end=0
    for a,b,low,tiles in data['intervals']:
        assert a==end and a<b
        end=b
        nodes=knots[a],knots[b]
        low_bounds=[[] for _ in range(M)]
        cached=[risk(y,LOW_BETA) for _,y,_ in nodes]
        for i,(_,_,rec) in enumerate(nodes):
            planes=[dict(z=z) for z in rec['z']]
            p=[prefixes(sub,planes) for sub,_,_ in nodes]
            v=concave_slopes(p[i])
            slope=[LOW_BETA/(1-LOW_BETA*t)**2 for t in v]
            for k in range(1,M+1):
                w=[slope[j]-slope[j+1] for j in range(k-1)]+[slope[k-1]]
                offset=-sum((LOW_BETA*t/(1-LOW_BETA*t))**2 for t in v[:k])
                lower=[(offset+sum(h*j for h,j in zip(w,pre[:k],strict=True)))/k for pre in p]
                low_bounds[k-1].append(max(cached[n][k-1]-lower[n] for n in range(2)))
        assert ceil_units(max(map(min,low_bounds)))==low<=LIMIT
        last=LOW_BETA
        for s,t,stored in tiles:
            s,t=F(s),F(t)
            assert s==last and s<t
            last=t
            center=(s+t)/2
            corners=[(sub,beta,risk(y,beta)) for (sub,y,_),beta in product(nodes,[s,t])]
            for k in range(1,M+1):
                best=None
                for _,_,rec in nodes:
                    d=rec['physical'][k-1]
                    z=[F(w,k*WEIGHT) for w in weights(d['z'],k)]
                    anchors=[center*F(v,POINT) for v in d['t']]
                    prices=[w/(1-v)**2 for w,v in zip(z,anchors,strict=True)]
                    offset=-sum(w*v*v for w,v in zip(prices,anchors,strict=True))
                    gap=max(cost[k-1]-offset-beta*support(sub['mass'],sub['background'],prices,sub['columns'])/Q
                            for sub,beta,cost in corners)
                    best=gap if best is None else min(best,gap)
                assert ceil_units(best)<=stored<=LIMIT
        assert last==1
    assert end==row['mass'][loc[0]]
    print('Exact rational slopes verified all reply/strength rectangles on layer 39.')


def check_sites():
    counts={}
    for record in read(OUTPUT.name):
        site=record['site']
        assert 'missing' not in record
        row,cert=record['row'],record['coarse']
        bounds,_=price(row,cert)
        assert bounds==record['bounds']
        p=record['physical']
        np.testing.assert_allclose(p['head'],p['flow'],rtol=0,atol=1e-8)
        if label(bounds)!='fail':
            assert not record['guarantees']
            continue
        counts[site]=counts.get(site,0)+1
        for key,out in record['guarantees'].items():
            assert out['status']=='pass'
            loc=MENU[int(key)]
            nodes={int(s):allocation_point(row,cert,loc,int(s),v) for s,v in out['refs'].items()}
            end=0
            for lo,hi,cap in out['intervals']:
                assert lo==end and lo<=hi and verify_segment((nodes[lo],nodes[hi]))==cap<=LIMIT
                end=hi
            assert end==row['mass'][loc[0]]
    print('Independently repriced mapped-site interval covers:',counts)


def summary():
    with (HERE/'read-one-controls.csv').open() as stream:
        controls = {(c['panel'],c['source'],int(c['index']),c['policy']):c for c in csv.DictReader(stream)}
    precise = read(FILE.name)
    assert not precise['unresolved']
    writer = csv.writer(sys.stdout,lineterminator='\n')
    names = ['priced','fixed','largest','nearest','disagreement']
    writer.writerow(['panel','source','index','guaranteed_positions','excluded_positions',
                     'initial_priced',*[n+'_all_replies' for n in names],*[n+'_actual' for n in names]])
    for r in read(PROOF.name):
        label_panel = 'holdout' if r['panel']=='reservoir' else 'development'
        key = label_panel,r['source'],r['index']
        status = {int(idx):v['status'] for idx,v in r['locations'].items()}
        primary = status[r['priced']]
        if key==('holdout','Upper Ness',39):
            assert primary=='unresolved'
            status[r['priced']] = 'pass'
        counts = Counter(status.values())
        assert counts['pass']+counts['fail']==len(MENU)
        readings = [controls[(*key,n)] for n in names]
        chosen = [MENU.index((int(c['group']),int(c['column']))) for c in readings]
        writer.writerow([r['panel'],r['source'],r['index'],counts['pass'],counts['fail'],primary,
                         *(status[idx] for idx in chosen),*(c['decision'] for c in readings)])


if __name__=='__main__':
    alpha = F(1023,1024)
    a = alpha / (34*(1-alpha*F(32,34))**2)
    h = F(17,588*34)
    w = h/(a+h)
    assert w*a == (1-w)*h == F(34782,40907857) > F(LIMIT,10**12)
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',nargs='?',choices=['verify','summary'],default='verify')
    if parser.parse_args().mode=='summary':
        summary()
    else:
        check_last()
        check_sites()
