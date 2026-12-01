"""Quantify exact tail dependence on one region along two frozen pressure policies."""
import csv
from fractions import Fraction as F
from itertools import pairwise
from time import process_time

from compromise_verify import ALLOCATION
from pressure_gap import HERE,read
from read_one import MENU
from regional_bolstern import tiles
from regional_holdout import sources
from regional_rocks import fields
from regional_study import assemblies
from regional_verify import realized,state_at
from pair_transfer import Independent,N,Plenum


def local_values(row,loc,raw,s,allocation,g):
    model=state_at(row,loc,s,raw)
    sub,mass,_=model
    cols=sub['columns'][g]
    start=sum(map(len,sub['columns'][:g]))
    size=len(cols)
    total=sub['mass'][g]*ALLOCATION
    responses=[]
    for j in range(size+1):
        x=allocation.copy()
        x[start:start+size]=[total*int(i==j) if j<size else F(total,size) for i in range(size)]
        responses.append(realized(model,x))
    fixed={}
    variable={}
    for i,hits in enumerate(zip(*responses[:-1],strict=True)):
        if min(hits)==max(hits):
            fixed[i]=hits[0]
        else:
            variable[i]=max(hits)
    assert mass[g]>0 and variable
    def risks(values):
        a,b=sorted(values,reverse=True)[:2]
        return a/(2-a),(a/(2-a)+b/(2-b))/2
    actual=list(zip(*(risks(v) for v in responses),strict=True))
    n=sum(v>=max(variable.values()) for v in fixed.values())
    assert [max(arr[:-1])==arr[-1] for arr in actual]==[n>=1,n>=2]
    return fixed,variable,min(n,2)


def coverage(row,loc,raw,rule):
    knots=list(map(F,rule['knots']))
    ends=[list(map(F,v)) for v in rule['endpoints']]
    sizes=[F(0)]*3
    for j,(left,right) in enumerate(pairwise(knots)):
        def evaluate(t):
            return local_values(row,loc,raw,left+t*(right-left),
                                [a+t*(b-a) for a,b in zip(ends[j],ends[j+1],strict=True)],8)
        f0,v0,_=evaluate(0)
        f1,v1,_=evaluate(1)
        assert f0.keys()==f1.keys() and v0.keys()==v1.keys()
        points={F(0),F(1)}
        for i in f0:
            for h in v0:
                a,b=f0[i]-v0[h],f1[i]-v1[h]
                if a*b<0:
                    points.add(a/(a-b))
        for a,b in pairwise(sorted(points)):
            evaluate(a)
            _,_,n=evaluate((a+b)/2)
            sizes[n]+=(b-a)*(right-left)/knots[-1]
    assert sum(sizes)==1
    return sizes


def main():
    start=process_time()
    key,row,_,_,shared=sources()[0]
    cases=[('Descalvado',row,assemblies(key,row),shared)]
    original=next(d for d in read('regional-bolstern-policy.json.gz')['rows'] if d['tile']==47 and d['read']==59)
    i,_,_,sha,a=list(tiles())[-1]
    assert i==47 and original['sha256']==sha
    row,raw=fields({'head':Independent(N),'flow':Plenum()},a)
    cases.append(('Bolstern',row,raw,original['remote']))
    out=[]
    for site,row,raw,shared in cases:
        item,=[d for d in read('regional-disclosure.json.gz')['rows'] if d['key'][0]==site and d['key'][-1]==59]
        assert item['group']==8 and item['arms'][0]['status']=='global affine'
        for name,rule in [('shared',shared),('maximum',item['arms'][0]['rule'])]:
            for native,field in raw.items():
                lengths=coverage(row,MENU[59],field,rule)
                out.append(dict(site=site,background=name,assembly=native,both_sensitive=str(lengths[0]),
                                only_top_two_sensitive=str(lengths[1]),neither_sensitive=str(lengths[2])))
    with (HERE/'regional-rank.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(out[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
