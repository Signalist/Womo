"""Independently check finite-risk minima and minimax intervals over 33-coordinate allocations."""
import json
from fractions import Fraction as F
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'throughflow'))
from overlap_records import COLUMNS,Q
from exact_records import verify as verify_unshifted

families=[[(int(c),int(c)+1) for c in cols] for cols in COLUMNS]


def extreme(mass,high_first):
    exposure=[0]*33
    for q,family in zip(mass,families,strict=True):
        def priority(pattern):
            hits=len(set(pattern)&{1,2,3})
            high=int(1 in pattern)
            return (high,hits,pattern) if high_first else (hits,high,pattern)
        for j in min(family,key=priority):
            exposure[j]+=q
    return exposure


def dual_floor(mass,b,g,point,value):
    constant=value-sum(a*z for a,z in zip(g,point))
    return constant+sum(a*z for a,z in zip(g,b))+sum(q*min(g[i]+g[j] for i,j in group)
                                                       for q,group in zip(mass,families,strict=True))


def scores(point,eta,d):
    value=[1/(1-(1-eta)*F(p,d)) for p in point]
    ordered=sorted(range(33),key=lambda j:value[j],reverse=True)
    assert ordered[0]==1 and set(ordered[:3])=={1,2,3}
    result=[]
    for k in (1,3):
        grad=[F(0)]*33
        for j in ordered[:k]:
            grad[j]=(1-eta)*value[j]**2/(k*d)
        result.append((sum(value[j] for j in ordered[:k])/k,grad))
    return result


def main():
    base=json.loads((HERE.parent/'throughflow/overlap-records.json').read_text())['rows']
    archive=json.loads((HERE/'conflict.json').read_text())
    general=json.loads((HERE/'catalogues.json').read_text())
    assert sum(general['raw'].values())==65535 and len(general['minimal'])==167
    assert sum(bool(r['failures']) for r in archive['families'])==27
    count=0
    for raw,r in zip(base,archive['rows'],strict=True):
        assert (r['core'],r['i'])==(raw['core'],raw['i'])
        m=raw['mass']
        b=[0]*33
        b[1:4]=[r['high'],r['middle'],r['middle']]
        d=Q+sum(b)
        assert d==r['total']
        lower=[sum(q for q,f in zip(m,families) if all(j in pattern for pattern in f)) + b[j] for j in range(33)]
        upper=[sum(q for q,f in zip(m,families) if any(j in pattern for pattern in f)) + b[j] for j in range(33)]
        assert min(lower[2:4])>max(upper[:1]+upper[4:]) and lower[1]>max(upper[2:4])
        assert F(d-min(lower[2:4]),d-upper[1])**2==F(r['slope_ratio'])<2
        a=[v+z for v,z in zip(extreme(m,True),b)]
        c=[v+z for v,z in zip(extreme(m,False),b)]
        step=[c1-a1 for a1,c1 in zip(a,c)]
        for val in r['contrasts']:
            eta=F(val['eta'])
            first,g1=scores(a,eta,d)[0]
            third,g3=scores(c,eta,d)[1]
            assert [first,third]==list(map(F,val['minimum']))
            assert dual_floor(m,b,g1,a,first)==first and dual_floor(m,b,g3,c,third)==third
            assert val['free']==step[1] and step[1]>0
            fraction=F(val['t'])/step[1]
            assert 0<=fraction<=1
            point=[z+fraction*v for z,v in zip(a,step)]
            (v1,g1),(v3,g3)=scores(point,eta,d)
            excess1,excess3=v1-first,v3-third
            u1,u3=[sum(w*z for w,z in zip(g,step)) for g in (g1,g3)]
            mixing=-u3/(u1-u3)
            assert 0<mixing<1
            combo=[mixing*x+(1-mixing)*y for x,y in zip(g1,g3)]
            floor=dual_floor(m,b,combo,point,mixing*excess1+(1-mixing)*excess3)
            ceiling=max(excess1,excess3)
            assert ceiling==F(val['upper']) and floor==F(val['lower'])
            assert ceiling-floor<F(1,10**13) and F(0)<F(val['guaranteed'])<=ceiling
            count+=1
    verify_unshifted()
    print(count,'full-catalogue supporting inequalities and feasible minimax brackets verified.')


if __name__=='__main__':
    main()
