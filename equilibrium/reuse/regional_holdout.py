"""Deploy two locked Descalvado certificates on the omitted native Herten tiles."""
import csv
from fractions import Fraction as F
from hashlib import sha256
from time import process_time

import numpy as np

from affine_transfer import cases
from aquifer_sources import CACHE, decode
from compromise_verify import ALLOCATION
from pair_transfer import Independent, N, Plenum
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from read_one_study import write
from regional_fit import references
from regional_price import challengers
from regional_rocks import fields, mandatory, test
from regional_summary import check_rule
from regional_verify import lower, responding, upper


def tiles():
    for meta in read('aquifer-sources.json'):
        if meta['site']!='Herten':
            continue
        raw=(CACHE/('Herten-'+meta['file'])).read_bytes()
        assert sha256(raw).hexdigest()==meta['sha256']
        f,pitch,_=decode(raw)
        assert list(f.shape)==meta['shape'] and pitch==meta['pitch_m']
        h,w=f.shape
        ny,nx=h//N,w//N
        n=nx*ny
        known={(2*j+1)*n//24 for j in range(12)}
        unused=sorted(set(range(n))-known)
        assert len(known)==12 and len(unused)==28
        for rank,idx in enumerate(unused):
            y=h%N//2+(idx//nx)*N
            x=w%N//2+(idx%nx)*N
            a=f[y:y+N,x:x+N].copy()
            assert a.shape==(N,N) and a.min()>0
            yield meta['file'],idx,rank,y,x,sha256(a.astype('<f8').tobytes()).hexdigest(),a/np.sqrt(a.min()*a.max())


class Transfer:
    def __init__(self,src,target,loc):
        self.src,self.target,self.loc=src,target,loc
        self.scale=F(target['mass'][loc[0]],src['mass'][loc[0]])

    def at(self,s,entries):
        source=condition(self.src,self.loc,s)
        target=condition(self.target,self.loc,self.scale*s)
        out=[]
        off=0
        for old,new,cols in zip(source['mass'],target['mass'],source['columns'],strict=True):
            block=[F(v) for v in entries[off:off+len(cols)]]
            assert sum(block)==old*ALLOCATION
            if old:
                out.extend(a*new/old for a in block)
            else:
                out.extend([new*ALLOCATION]+[F(0)]*(len(cols)-1))
            off+=len(cols)
        assert off==len(entries)
        return out

    def cuts(self,old):
        return [dict(c,s=self.scale*c['s'],competitor=self.at(c['s'],c['competitor'])) for c in old]

    def rule(self,old):
        ss=list(map(F,old['knots']))
        return dict(knots=[self.scale*s for s in ss],
                    endpoints=[self.at(s,x) for s,x in zip(ss,old['endpoints'],strict=True)],
                    proof=dict(cells=[dict(c,a=self.scale*F(c['a']),b=self.scale*F(c['b']))
                                      for c in old['proof']['cells']]))


def sources():
    aq=read('regional-aquifer.json.gz')
    extra=read('regional-neighbor.json.gz')
    first=aq['rows'][0]['attempts'][0]['balance']
    second=next(a['rule'] for a in extra['attempts'] if max(a['rule']['proof']['checked'].values())<=LIMIT)
    source={tuple(i):r for *i,r in cases() if i[0]=='aquifer'}
    frozen=[]
    for item,rule in zip(aq['rows'],(first,second),strict=True):
        key=tuple(item['case'])
        frozen.append((key,source[key],item['group'],challengers(key),rule))
    return frozen


def run():
    models=sources()
    engines={'head':Independent(N),'flow':Plenum()}
    budget=dict(start=process_time(),lp=0,max_lp=9000,cpu_cap=360)
    out,oracle=[],[]
    for face,idx,rank,y,x,sha,a in tiles():
        row,raw=fields(engines,a)
        for key,src,g,cuts,policy in models:
            loc=MENU[key[-1]]
            transfer=Transfer(src,row,loc)
            frozen=transfer.cuts(cuts)
            rule=transfer.rule(policy)
            assert responding(row,loc,rule)[1]==[g]
            lows={k:lower(row,loc,frozen,v,g,'affine') for k,v in raw.items()}
            highs={k:upper(row,loc,rule,v,(1,2),verify_saved=False) for k,v in raw.items()}
            test_status=''
            needed=[]
            if rank in (7,21):
                q=row['mass'][loc[0]]
                refs=references(row,loc,sorted({j*q//16 for j in range(17)}),budget)
                common=test(row,loc,raw,refs,budget,'affine',(1,2))
                test_status=common['status']
                entry=dict(face=face,tile=idx,read=key[-1],result=common)
                if test_status=='pass':
                    assert check_rule(row,loc,common['rule'],raw)<=LIMIT and max(lows.values())<=LIMIT
                if test_status=='fail':
                    bounds=mandatory(row,loc,common['cuts'],raw)
                    needed=[j for j,r in bounds.items() if min(r['affine'].values())>LIMIT]
                    for j in needed:
                        assert {k:lower(row,loc,common['cuts'],v,j,'affine') for k,v in raw.items()}==bounds[j]['affine']
                    entry['bounds']=bounds
                oracle.append(entry)
            out.append(dict(face=face,tile=idx,rank=rank,y=y,x=x,sha256=sha,read=key[-1],candidate=g,
                            **{'lower_'+k:v for k,v in lows.items()},**{'upper_'+k:v for k,v in highs.items()},
                            necessary=int(min(lows.values())>LIMIT),sufficient=int(max(highs.values())<=LIMIT),
                            oracle=test_status,oracle_regions=' '.join(map(str,needed))))
        if rank==27:
            print(face,'cumulative LP',budget['lp'],'CPU',round(process_time()-budget['start'],2),flush=True)
        assert budget['lp']<=budget['max_lp'] and process_time()-budget['start']<=budget['cpu_cap']
    assert len(out)==336 and len(oracle)==24
    with (HERE/'regional-holdout.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    elapsed=process_time()-budget['start']
    write(HERE/'regional-holdout.json.gz',dict(oracle=oracle,solves=336,lp=budget['lp'],cpu=elapsed))


if __name__=='__main__':
    run()
