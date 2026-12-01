"""Verify regional lower and upper witnesses by explicitly allocating every unit of mass."""
from bisect import bisect_right
from fractions import Fraction as F
from itertools import pairwise
from math import ceil, floor

from affine_transfer import cases
from compromise_verify import ALLOCATION, M, POINT, Q, UNIT, WEIGHT
from pressure_gap import read
from read_one import LIMIT, MENU, condition
from regional_study import PRIMARY, assemblies


def state_at(row,loc,s,raw):
    sub=condition(row,loc,s)
    if raw is None:
        return sub,[F(v,Q) for v in sub['mass']],[F(v,Q) for v in sub['background']]
    g,c=loc
    mass,bg=[list(v) for v in raw]
    taken=mass[g]*F(s,row['mass'][g])
    mass[g]-=taken
    bg[c]+=taken
    bg[c+1]+=taken
    return sub,mass,bg


def realized(model,allocation):
    sub,mass,bg=model
    y=bg.copy()
    pos=0
    for cols,m,q in zip(sub['columns'],mass,sub['mass'],strict=True):
        amounts=list(map(F,allocation[pos:pos+len(cols)]))
        pos+=len(cols)
        assert min(amounts)>=0 and sum(amounts)==q*ALLOCATION
        for c,a in zip(cols,amounts,strict=True):
            contribution=m*a/(q*ALLOCATION) if q else m*int(c==cols[0])
            y[c]+=contribution
            y[c+1]+=contribution
    assert pos==len(allocation) and min(y)>=0 and max(y)<=1
    return y


def lower(row,loc,cuts,raw,g,kind,*,signed=False):
    """Reconstruct a minimizing response; restrict one region or a set of them."""
    if not cuts:
        return 0
    assert sum(c['weight'] for c in cuts)==WEIGHT
    nodes=sorted({c['s'] for c in cuts})
    data={s:state_at(row,loc,s,raw) for s in nodes}
    q=row['mass'][loc[0]]
    prices={s:[F(0)]*M for s in nodes}
    planes=[]
    for c in cuts:
        s,k,w=c['s'],c['k'],F(c['weight'],WEIGHT)
        assert 0<=s<=q and w>0 and F(c['beta'])==F(1,2)
        ys=realized(data[s],c['competitor'])
        target=sum(y/(2-y) for y in sorted(ys,reverse=True)[:k])/k
        assert len(set(c['indices']))==len(c['indices'])==len(c['points'])==k
        terms=[]
        for i,p in zip(c['indices'],c['points'],strict=True):
            assert 0<=p<POINT and 0<=i<M
            anchor=F(p,POINT)
            dy=2/(2-anchor)**2
            prices[s][i]+=w*dy/k
            terms.append((i,anchor,dy))
        planes.append((s,w,target,terms))
    sub=data[nodes[0]][0]
    chosen={}
    restricted={g} if isinstance(g,int) else set(g)
    for j,cols in enumerate(sub['columns']):
        def price(c,s):
            return prices[s][c]+prices[s][c+1]
        if j not in restricted:
            chosen[j]={s:[(min(cols,key=lambda c:price(c,s)),data[s][1][j])] for s in nodes}
        elif kind=='fixed':
            c=min(cols,key=lambda c:sum(data[s][1][j]*price(c,s) for s in nodes))
            chosen[j]={s:[(c,data[s][1][j])] for s in nodes}
        else:
            assert kind=='affine'
            endpoints=[state_at(row,loc,v,raw)[1][j] for v in (0,q)]
            def factor(side,s):
                return endpoints[side]*(F(s,q) if side else 1-F(s,q))
            idx=[min(cols,key=lambda c:sum(factor(side,s)*price(c,s) for s in nodes))
                 for side in (0,1)]
            chosen[j]={s:[(c,factor(side,s)) for side,c in enumerate(idx)] for s in nodes}
    hits={s:data[s][2].copy() for s in nodes}
    for j,by_node in chosen.items():
        for s,values in by_node.items():
            assert sum(v for _,v in values)==data[s][1][j]
            for c,v in values:
                hits[s][c]+=v
                hits[s][c+1]+=v
    total=F(0)
    for s,w,target,terms in planes:
        tangent=sum(a/(2-a)+dy*(hits[s][i]-a) for i,a,dy in terms)/len(terms)
        total+=w*(tangent-target)
    return total if signed else max(0,floor(total*UNIT))


def upper(row,loc,rule,raw,tails,*,verify_saved=True):
    knots=list(map(F,rule['knots']))
    assert knots[0]==0 and knots[-1]==row['mass'][loc[0]] and knots==sorted(set(knots))
    hits=[realized(state_at(row,loc,s,raw),x) for s,x in zip(knots,rule['endpoints'],strict=True)]
    prev=knots[0]
    bound=0
    for cell in rule['proof']['cells']:
        a,b=F(cell['a']),F(cell['b'])
        left=bisect_right(knots,a)-1
        assert a==prev and a<b<=knots[left+1]
        prev=b
        for s in (a,b):
            t=(s-knots[left])/(knots[left+1]-knots[left])
            y=[x+(z-x)*t for x,z in zip(hits[left],hits[left+1],strict=True)]
            sub,mass,bg=state_at(row,loc,s,raw)
            for k,p in zip(tails,cell['proofs'],strict=True):
                assert len(p['w'])==len(p['t'])==M and sum(p['w'])==k*WEIGHT and 0<=min(p['w'])<=max(p['w'])<=WEIGHT
                assert min(p['t'])>=0 and max(p['t'])<POINT
                anchors=[F(n,POINT) for n in p['t']]
                slopes=[F(w,k*WEIGHT)*F(1,2)/(1-u)**2 for w,u in zip(p['w'],anchors,strict=True)]
                # Construct the conditional allocation attaining this supporting plane's minimum.
                optimal=bg.copy()
                for cols,m in zip(sub['columns'],mass,strict=True):
                    c=min(cols,key=lambda j:slopes[j]+slopes[j+1])
                    optimal[c]+=m
                    optimal[c+1]+=m
                plane=sum(F(w,k*WEIGHT)*(u/(1-u)+(v/2-u)/(1-u)**2)
                          for w,u,v in zip(p['w'],anchors,optimal,strict=True))
                cost=sum(v/(2-v) for v in sorted(y,reverse=True)[:k])/k
                cap=ceil(UNIT*(cost-plane))
                if raw is None and verify_saved:
                    assert cap<=p['cap']
                bound=max(bound,cap)
    assert prev==knots[-1]
    return bound


def responding(row,loc,rule):
    knots=list(map(F,rule['knots']))
    xs=[list(map(F,v)) for v in rule['endpoints']]
    start=0
    changing=[]
    nonlinear=[]
    for g,cols in enumerate(condition(row,loc,0)['columns']):
        block=[v[start:start+len(cols)] for v in xs]
        start+=len(cols)
        prop={tuple(a/sum(v) for a in v) for v in block if sum(v)}
        if len(prop)>1:
            changing.append(g)
        if any(any(x!=v+(w-v)*s/knots[-1] for x,v,w in zip(at,block[0],block[-1],strict=True))
               for s,at in zip(knots,block,strict=True)):
            nonlinear.append(g)
    return changing,nonlinear


def structure(row,loc,rule):
    changing,nonlinear=responding(row,loc,rule)
    assert changing==[4,15] and nonlinear==[15]
    knots=list(map(F,rule['knots']))
    xs=[list(map(F,v)) for v in rule['endpoints']]
    # The exchange in 15 changes hits 12 and 14 oppositely. Check the clipping
    # relation at each endpoint and midpoint on the delivered digital policy.
    for i,(a,b) in enumerate(pairwise(knots)):
        for t in (F(0),F(1,2),F(1)):
            s=a+(b-a)*t
            v=[x+(z-x)*t for x,z in zip(xs[i],xs[i+1],strict=True)]
            model=state_at(row,loc,s,None)
            start=sum(map(len,model[0]['columns'][:15]))
            amount=v[start]
            v[start+1]+=amount
            v[start]=0
            u=realized(model,v)
            assert amount==min((knots[-1]-s)*ALLOCATION,max(F(0),(u[14]-u[12])*Q*ALLOCATION/2))
    return changing,nonlinear


def main():
    row=next(r for *ident,r in cases() if tuple(ident)==PRIMARY)
    loc=MENU[PRIMARY[-1]]
    initial,refined,two=[read(n+'.json.gz') for n in ('regional-study','regional-refine','regional-two')]
    a=next(d for d in initial['trials'] if d['kind']=='fixed' and d.get('cuts'))
    witnesses=[(15,initial['cuts'],initial['complement']['affine'],'affine'),
               (4,a['cuts'],refined['complements']['4'],'fixed')]
    raw=assemblies(PRIMARY,row)
    for g,cuts,saved,kind in witnesses:
        values={name:lower(row,loc,cuts,v,g,kind) for name,v in raw.items()}
        assert values==saved and min(values.values())>LIMIT
        print('necessary',g,kind,values)
    result=next(a['rule'] for d in two['trials'] for a in d['attempts']
                if a['rule']['proof'] and max(a['rule']['proof']['checked'].values())<=LIMIT)
    caps={name:upper(row,loc,result,v,[1,2]) for name,v in raw.items()}
    assert caps==result['proof']['checked'] and max(caps.values())<=LIMIT
    print('sufficient',structure(row,loc,result),'all-reply upper',caps,'knots',result['knots'])


if __name__=='__main__':
    main()
