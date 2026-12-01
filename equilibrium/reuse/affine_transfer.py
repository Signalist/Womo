"""Two counter-replies for any globally affine allocation, at half blockage."""
from fractions import Fraction as F
from itertools import combinations
from time import process_time

import numpy as np

from absolute import shares, tail_costs
from affine_reply import exact_lower
from aquifer_study import OUTPUT as AQU
from before_read import PROOF, PUBLIC
from compromise import Program
from compromise_verify import POINT, Q, WEIGHT
from local import M
from pressure_gap import HERE, read
from read_one import LIMIT, MENU, condition
from read_one_study import write

OUT=HERE/'affine-transfer.json.gz'


def cases():
    for row,known in zip(read(PUBLIC.name),read(PROOF.name),strict=True):
        assert all(row[k]==known[k] for k in ('source','index','panel'))
        for idx,entry in known['locations'].items():
            if entry['status']=='pass' or (row['panel']=='reservoir' and row['index']==39 and int(idx)==known['priced']):
                yield row['panel'],row['source'],str(row['index']),int(idx),row['row']
    for case in read(AQU.name):
        for idx,entry in case['guarantees'].items():
            assert entry['status']=='pass'
            yield 'aquifer',case['site'],f"{case['face']}/{case['z']}/{case['x']}",int(idx),case['row']


def cut(row,loc,s,k):
    sub=condition(row,loc,s)
    y=[F(a,Q) for a in sub['background']]
    for m,cols in zip(sub['mass'],sub['columns'],strict=True):
        for c in cols:
            for j in (c,c+1):
                y[j]+=F(m,Q*len(cols))
    ids=sorted(range(M),key=lambda j:-y[j])[:k]
    points=[round(POINT*y[j]) for j in ids]
    alt,_=Program(sub).solve(np.asarray([k]),None,24,inverse_contrast=2)
    cost=tail_costs([v/2 for v in shares(sub,alt['x'])])[k-1]
    prices=[F(0)]*M
    offset=-cost
    for j,n in zip(ids,points,strict=True):
        u=F(n,2*POINT)
        prices[j]=1/(2*k*(1-u)**2)
        offset-=(u/(1-u))**2/k
    proof=dict(s=s,k=k,beta='1/2',indices=ids,points=points,competitor=alt['x'])
    return proof,prices,offset


def two_replies(row,idx):
    loc=MENU[idx]
    q=row['mass'][loc[0]]
    ends=[condition(row,loc,s) for s in (0,q)]
    pair=[cut(row,loc,0,2),cut(row,loc,3*q//4,1)]
    groups=[]
    intercept=[c[2] for c in pair]
    candidates={F(0),F(1)}
    for e,r in enumerate(ends):
        prices=[]
        for j,(c,g,_) in enumerate(pair):
            t=F(c['s'],q)
            v=[z*(t if e else 1-t) for z in g]
            intercept[j]+=sum(a*b for a,b in zip(v,r['background'],strict=True))/Q
            prices.append(v)
        for m,cols in zip(r['mass'],r['columns'],strict=True):
            if not m:
                continue
            lines=[]
            for c in cols:
                a,b=[v[c]+v[c+1] for v in prices]
                lines.append((b,a-b))
            groups.append((F(m,Q),lines))
            for (b1,a1),(b2,a2) in combinations(lines,2):
                if a1!=a2:
                    t=(b2-b1)/(a1-a2)
                    if 0<t<1:
                        candidates.add(t)
    def value(t):
        return t*intercept[0]+(1-t)*intercept[1]+sum(m*min(b+a*t for b,a in lines) for m,lines in groups)
    t=max(sorted(candidates),key=value)
    # Rounding the final positive mixture preserves dual feasibility.
    n=round(t*WEIGHT)
    proof=[dict(c[0],weight=w) for c,w in zip(pair,(n,WEIGHT-n),strict=True) if w]
    return exact_lower(row,loc,proof),proof


def run():
    start=process_time()
    out=[]
    for panel,source,index,idx,row in cases():
        assert process_time()-start<180
        lower,proof=two_replies(row,idx)
        out.append(dict(panel=panel,source=source,index=index,idx=idx,lower=lower,cuts=proof))
    write(OUT,out)
    print('reads',len(out),'excluded',sum(v['lower']>LIMIT for v in out),'LPs',2*len(out),
          'CPU',round(process_time()-start,3))


if __name__=='__main__':
    run()
