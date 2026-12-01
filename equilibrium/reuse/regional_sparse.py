"""Count responsive regions on the fixed three-core panel, with certified upper and lower bounds."""
import argparse
from fractions import Fraction as F
from math import ceil, floor
from time import process_time

from compromise_verify import UNIT
from pair_transfer import Independent, N, Plenum, sections
from pressure_gap import HERE, read
from read_one import LIMIT, MENU
from read_one_study import write
from regional_fit import Space, fit, references
from regional_price import Price
from regional_rocks import core_data, fields, test


def ranked(prices):
    order=None
    bounds={}
    for name,p in prices.items():
        base=[p.cost(g,'fixed') for g in range(len(p.cols))]
        gain={g:v-p.cost(g,'fixed',p.cols[g]) for g,v in enumerate(base) if p.mass[g] and len(p.cols[g])>1}
        assert all(v>=0 for v in gain.values())
        best=sorted(gain,key=lambda g:(-gain[g],g))
        if name=='digital':
            order=best
        total=p.off+sum(base)
        bounds[name]=[max(0,floor(UNIT*(total-sum(gain[g] for g in best[:j])))) for j in range(4)]
    return order,bounds


def run(core):
    old=read('regional-'+core+'.json.gz')
    volume,digest=core_data(core)
    assert old['sha256']==digest
    engines={'head':Independent(N),'flow':Plenum()}
    budget=dict(lp=0,start=process_time(),max_lp=8000-old['lp'],cpu_cap=360-old['cpu'])
    out=[]
    solves=0
    for (i,z,sha,a),prior in zip(sections(volume),old['rows'],strict=True):
        assert (i,z,sha)==(prior['index'],prior['z'],prior['sha256'])
        d=dict(index=i,common=prior['status'],lo=0,hi=None,attempts=[])
        out.append(d)
        if prior['tests'][0]['status']=='pass':
            d['hi']=0
            continue
        row,raw=fields(engines,a)
        solves+=2
        loc=MENU[41]
        q=row['mass'][loc[0]]
        refs=references(row,loc,sorted({j*q//16 for j in range(17)}),budget)
        if d['common']=='unresolved':
            rule=prior['tests'][1].get('rule',{})
            d['refinements']=[]
            for grid in (32,64):
                cells=(rule.get('proof') or {}).get('cells',[])
                worst=sorted(cells,key=lambda c:-max(p['cap'] for p in c['proofs']))[:4]
                pts={j*q//grid for j in range(grid+1)}
                for c in worst:
                    left,right=F(c['a']),F(c['b'])
                    pts.update(n for v in (left,(left+right)/2,right) for n in (floor(v),ceil(v)))
                refs.update(references(row,loc,sorted(pts-refs.keys()),budget))
                common=test(row,loc,raw,refs,budget,'affine',(1,2))
                d['refinements'].append(common)
                if common['status']=='pass':
                    d['common']='shared affine passes'
                    break
                rule=common.get('rule',{})
        if d['common']=='shared affine passes':
            d['hi']=sum(bool(v) for v in row['mass'])
        space=Space(row,loc,[0,q],'fixed',{})
        _,_,cuts=fit(space,refs,budget,unrestricted_knots=True)
        d['cuts']=cuts
        if not cuts:
            # Zero lower remains valid; use deterministic lexicographic ties.
            order=[g for g,cols in enumerate(space.cols) if row['mass'][g] and len(cols)>1]
        else:
            order,d['lower']=ranked({k:Price(row,loc,cuts,v) for k,v in raw.items()})
            d['lo']=sum(min(v[j] for v in d['lower'].values())>LIMIT for j in range(4))
        for size in (1,2,3):
            if d['lo']>size:
                continue
            kinds=['affine' if g in order[:size] else 'fixed' for g in range(len(space.cols))]
            trial=test(row,loc,raw,refs,budget,kinds,(1,2))
            trial['regions']=order[:size]
            d['attempts'].append(trial)
            if trial['status']=='pass':
                d['hi']=size
                break
        assert d['hi'] is None or d['hi']>=d['lo']
        print(core,i,d['common'],d['lo'],d['hi'],budget['lp'],flush=True)
    elapsed=process_time()-budget['start']
    assert budget['lp']<=budget['max_lp'] and elapsed<=budget['cpu_cap']
    write(HERE/f'regional-sparse-{core}.json.gz',dict(core=core,rows=out,lp=budget['lp'],cpu=elapsed,solves=solves))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('core',choices=['doddington','ketton','estaillades'])
    run(p.parse_args().core)
