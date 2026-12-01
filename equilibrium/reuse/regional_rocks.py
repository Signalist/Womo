"""Apply the frozen full-interface comparisons to each of the three scanned cores."""
import argparse
from math import floor
from time import process_time

from compromise_verify import UNIT
from pair_rocks import CARBONATES
from pair_transfer import Independent, N, Plenum, nominal_field, read_volume, sections
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition, state
from read_one_precision import native
from read_one_study import write
from regional_fit import Space, fit, references
from regional_price import Price
from regional_refine import balance
from regional_study import confirmed
from regional_two import archive_rule


def mandatory(row,loc,cuts,raw):
    """Allow independent adjustments everywhere except in one designated region."""
    if not cuts:
        return {}
    prices={name:Price(row,loc,cuts,v) for name,v in raw.items()}
    all_bounds={}
    for name,p in prices.items():
        free=[p.cost(g,'fixed',cols) for g,cols in enumerate(p.cols)]
        total=p.off+sum(free)
        for g,cols in enumerate(p.cols):
            if not row['mass'][g] or len(cols)<2:
                continue
            b=all_bounds.setdefault(g,{})
            for mode in ('fixed','affine'):
                b.setdefault(mode,{})[name]=max(0,floor(UNIT*(total-free[g]+p.cost(g,mode))))
    return all_bounds


def test(row,loc,raw,refs,budget,kind,tails,*,balanced=False):
    subset={s:{k:r[k] for k in tails} for s,r in refs.items()}
    q=row['mass'][loc[0]]
    knots=sorted(refs) if balanced else [0,q]
    pools={loc[0]:condition(row,loc,0)['columns'][loc[0]]} if balanced else {}
    space=Space(row,loc,knots,kind,pools)
    weights,score,_=fit(space,subset,budget)
    out=dict(kind=kind,tails=list(tails),fit=score,balanced=balanced,lower={},status='unresolved')
    if score<=LIMIT/UNIT+1e-8 or balanced:
        ends=space.allocations(weights)
        if balanced:
            knots,ends=balance(row,loc,[ends[0],ends[-1]])
        proof=confirmed(row,loc,knots,ends,budget,raw,depth=5,tails=tails)
        out['rule']=archive_rule(knots,ends,proof)
        if proof and max(proof['checked'].values())<=LIMIT:
            out['status']='pass'
            return out
    if kind=='affine' and not balanced:
        _,_,cuts=fit(space,subset,budget,unrestricted_knots=True)
        out['cuts']=cuts
        out['lower']={k:Price(row,loc,cuts,v).score(kind,{}) if cuts else 0 for k,v in raw.items()}
        if min(out['lower'].values())>LIMIT:
            out['status']='fail'
    return out


def core_data(core):
    if core=='doddington':
        return read_volume()
    _,fid,md5,member=next(v for v in CARBONATES if v[0]==core)
    return read_volume(core,'https://ndownloader.figshare.com/files/'+fid,md5,member)


def fields(engines,a):
    rows={}
    raw={'digital':None}
    for name,engine in engines.items():
        p,f=nominal_field(engine,a)
        rows[name]=state(f)
        raw[name]=native(f,None)
    assert all(rows['head'][k]==rows['flow'][k] for k in ('mass','background'))
    return rows['head'],raw


def run(core):
    volume,digest=core_data(core)
    previous=read('pair-rocks.json.gz')
    assert digest==previous['hashes'][core]
    hashes={r['index']:r['sha256'] for r in previous['rows'] if r['core']==core}
    budget=dict(start=process_time(),lp=0,max_lp=8000,cpu_cap=360)
    out=[]
    engines={'head':Independent(N),'flow':Plenum()}
    for i,z,pixel_hash,a in sections(volume):
        assert hashes[i]==pixel_hash
        row,raw=fields(engines,a)
        loc=MENU[41]
        q=row['mass'][loc[0]]
        d=dict(index=i,z=z,sha256=pixel_hash,tests=[],mandatory={})
        try:
            if budget['lp']+34>=budget['max_lp'] or process_time()-budget['start']>=budget['cpu_cap']:
                raise TimeoutError('rock budget')
            refs=references(row,loc,sorted({j*q//16 for j in range(17)}),budget)
            fixed=test(row,loc,raw,refs,budget,'fixed',(1,2))
            d['tests'].append(fixed)
            if fixed['status']=='pass':
                d['status']='shared affine passes'
            else:
                common=test(row,loc,raw,refs,budget,'affine',(1,2))
                d['tests'].append(common)
                if common['status']=='pass':
                    d['status']='shared affine passes'
                else:
                    separate=[test(row,loc,raw,refs,budget,'affine',(k,)) for k in (1,2)]
                    d['tests'].extend(separate)
                    d['status']='unresolved'
                    if any(t['status']=='fail' for t in separate):
                        d['status']='individual affine fails'
                    elif common['status']=='fail' and all(t['status']=='pass' for t in separate):
                        d['status']='disclosure crossing'
                    if common['status']=='fail':
                        d['mandatory']=mandatory(row,loc,common['cuts'],raw)
                        d['tests'].append(test(row,loc,raw,refs,budget,'affine',(1,2),balanced=True))
        except TimeoutError:
            d.setdefault('status','unresolved')
            d['reason']='budget'
        out.append(d)
        print(core,i,d['status'],[t['status'] for t in d['tests']],budget['lp'],round(process_time()-budget['start'],2),flush=True)
    write(HERE/f'regional-{core}.json.gz',dict(core=core,sha256=digest,rows=out,solves=2*len(out),
                                              lp=budget['lp'],cpu=process_time()-budget['start']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('core',choices=['doddington',*(v[0] for v in CARBONATES)])
    run(p.parse_args().core)
