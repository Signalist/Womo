"""Independently exclude straight or once-bent allocations using pressure evaluations."""
import gzip
import json
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, pairwise

from pair_rule import Record
from pair_transfer import HERE, TOL


def interval(rec,t,tails):
    a,b,*rest=[x+t*(y-x) for x,y in zip(rec.left,rec.right,strict=True)]
    def risks(x):
        p=sorted([2/(2-v) for v in (a+x,b-x,*rest)],reverse=True)
        return [sum(p[:k])/k for k in tails]
    center=max(F(0),min(rec.capacity,(b-a)/2))
    ideal=risks(center)
    def allowed(x):
        return all(u-v<=TOL for u,v in zip(risks(x),ideal,strict=True))
    def outward(end):
        if allowed(end):
            return end
        inside,outside=center,end
        for _ in range(45):
            trial=(inside+outside)/2
            if allowed(trial):
                inside=trial
            else:
                outside=trial
        return outside
    return outward(F(0)),outward(rec.capacity)


def extensions(i,j,a,b,leftside):
    t,lo,hi=i
    u,ll,hh=j
    def extrap(v,w,x):
        return v+(w-v)*(x-t)/(u-t)
    low,high=((hi,ll),(lo,hh)) if leftside else ((lo,hh),(hi,ll))
    return [(extrap(*low,a),extrap(*low,b),1),(extrap(*high,a),extrap(*high,b),-1)]


def incompatible(nodes):
    for (a,l,u),(b,m,n),(c,p,q) in combinations(nodes,3):
        if (c-a)*m>(c-b)*u+(b-a)*q or (c-a)*n<(c-b)*l+(b-a)*p:
            return True
    return False


def clip(poly,y0,y1,sign):
    def signed(v):
        t,z=v
        return sign*(z-y0-t*(y1-y0))
    out=[]
    for v,w in zip(poly,poly[1:]+poly[:1]):
        f,g=signed(v),signed(w)
        if f>=0:
            out.append(v)
        if f*g<0:
            u=f/(f-g)
            out.append(tuple(a+u*(b-a) for a,b in zip(v,w,strict=True)))
    return out


def no_bend_fits(nodes,r):
    for i in range(1,len(nodes)):
        first,last=nodes[:i],nodes[i:]
        if incompatible(first) or incompatible(last):
            continue
        a,b=first[-1][0],last[0][0]
        poly=[(0,0),(1,0),(1,r),(0,r)]
        for data,leftside in [(first,True),(last,False)]:
            for x,y in combinations(data,2):
                for l,h,sign in extensions(x,y,a,b,leftside):
                    poly=clip(poly,l,h,sign)
        if poly:
            return False
    return True


def main():
    originals=json.load(gzip.open(HERE/'pair-transfer.json.gz','rt'))
    rocks=json.load(gzip.open(HERE/'pair-rocks.json.gz','rt'))
    counts=Counter()
    for row in rocks['rows']:
        for name,data in row['assemblies'].items():
            src=originals['rows'][row['index']]['assemblies'][name] if row['core']=='doddington' else data
            rec=Record(tuple(map(F,src['left'])),tuple(map(F,src['right'])),F(src['capacity']))
            for ks,proof in zip([(1,),(2,),(1,2),(1,2),(1,2)],[*src['proofs'],data['free']],strict=True):
                if proof['status']!='fail':
                    continue
                base=rec.vertices()
                f=proof['factor']
                ts=[a+(b-a)*j/f for a,b in pairwise(base) for j in range(f)]+[F(1)]
                nodes=[(t,*interval(rec,t,ks)) for t in ts]
                if proof is data['free']:
                    assert no_bend_fits(nodes,rec.capacity)
                    counts['two_piece']+=1
                else:
                    assert incompatible(nodes)
                    counts['affine']+=1
    print(dict(counts))


if __name__=='__main__':
    main()
