"""Price arbitrary read-dependent redistribution within selected regional pools."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import floor

from absolute import shares, tail_costs
from compromise_verify import POINT, Q, UNIT, WEIGHT
from local import M
from pressure_gap import read
from read_one import MENU, condition
from reply_unrounded import raw_state, real_shares


def challengers(key):
    panel,source,index,idx=key
    if key==('reservoir','Upper Ness','39',44):
        return read('reveal-price-39.json.gz')['results'][-1]['cuts']
    row=next(r for r in read('reveal-panel.json.gz') if
             (r['panel'],r['source'],r['index'],r['idx'])==key)
    return next(r['cuts'] for r in row['results'] if r['tails']==[1,2])


def blocks(cols,pool):
    return [(c,) for c in cols if c not in pool]+([tuple(pool)] if pool else [])


class Price:
    """Weighted supporting planes, with pressure competitors feasible on the full simplex."""
    def __init__(self,row,loc,cuts,raw=None):
        q=row['mass'][loc[0]]
        self.cols=condition(row,loc,0)['columns']
        self.mass=[F(v,Q) for v in row['mass']] if raw is None else raw[0]
        self.g=loc[0]
        self.off=F(0)
        self.slopes=defaultdict(lambda:[F(0)]*M)
        assert cuts and sum(c['weight'] for c in cuts)==WEIGHT
        for c in cuts:
            s,k=c['s'],c['k']
            t=F(s,q)
            assert 0<=t<=1 and F(c['beta'])==F(1,2) and c['weight']>0
            assert len(c['points'])==len(set(c['indices']))==len(c['indices'])==k
            sub=condition(row,loc,s)
            if raw is None:
                b=[F(v,Q) for v in sub['background']]
                y=shares(sub,c['competitor'])
            else:
                _,_,m,b=raw_state(row,loc,s,*raw)
                y=real_shares(sub,m,b,c['competitor'])
            w=F(c['weight'],WEIGHT)
            self.off-=w*tail_costs([v/2 for v in y])[k-1]
            for j,n in zip(c['indices'],c['points'],strict=True):
                assert 0<=j<M and 0<=n<POINT
                h=F(n,POINT)
                slope=w/k*2/(2-h)**2
                self.off+=slope*b[j]-w/k*(h/(2-h))**2
                self.slopes[t][j]+=slope

    def cost(self,g,kind,pool=()):
        choices=blocks(self.cols[g],pool)
        cost=[[F(0) for _ in choices] for _ in range(1 if kind=='fixed' else 2)]
        m=self.mass[g]
        for t,vec in self.slopes.items():
            factors=([(1-t if g==self.g else 1)*m] if kind=='fixed' else
                     [(1-t)*m,t*(0 if g==self.g else m)])
            for j,group in enumerate(choices):
                v=min(vec[c]+vec[c+1] for c in group)
                for costs,factor in zip(cost,factors,strict=True):
                    costs[j]+=factor*v
        return sum(min(values) for values in cost)

    def score(self,kind,pools):
        return max(0,floor(UNIT*(self.off+sum(self.cost(g,kind,pools.get(g,()))
                                              for g in range(len(self.cols))))))

    def catalogue(self,kind):
        base=[self.cost(g,kind) for g in range(len(self.cols))]
        total=self.off+sum(base)
        out={}
        for g,cols in enumerate(self.cols):
            if self.mass[g]==0:
                continue
            pools=set(combinations(cols,2))
            if len(cols)>1:
                pools.add(cols)
            for pool in sorted(pools):
                out[g,pool]=max(0,floor(UNIT*(total-base[g]+self.cost(g,kind,pool))))
        return max(0,floor(UNIT*total)),out
