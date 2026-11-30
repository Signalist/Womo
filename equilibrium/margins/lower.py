"""One balanced defect load gives sharp lower tails across k and contrast."""
import itertools
import json
import numpy as np
from scipy.optimize import linprog
from service import HERE,volume,write
from strip_model import COLUMNS,GROUP,Pressure,specimen

def balanced(cols,weights,n,ordered=True):
    remaining = list(range(n))
    groups = [(set(map(int,c)),float(w)) for c,w in zip(cols,weights)]
    loads = np.zeros(n)
    while remaining:
        length = len(remaining)
        if ordered:
            index = {j:i for i,j in enumerate(remaining)}
            hist = np.zeros((length,length))
            for I,w in groups:
                pts = sorted(index[j] for j in I)
                assert pts[-1]-pts[0]+1==len(pts)
                hist[pts[0],pts[-1]]+=w
            forced = hist[::-1].cumsum(axis=0)[::-1].cumsum(axis=1)
            sizes = np.arange(length)[None,:]-np.arange(length)[:,None]+1
            density = np.full_like(forced,-np.inf)
            np.divide(forced,sizes,out=density,where=sizes>0)
            i,j = np.unravel_index(np.argmax(density),density.shape)
            block = set(remaining[i:j+1])
            level = density[i,j]
        else:
            options = (set(s) for k in range(1,length+1) for s in itertools.combinations(remaining,k))
            level,_,block = max(((sum(w for I,w in groups if I<=s)/len(s),len(s),s) for s in options),
                                key=lambda v:(v[0],v[1]))
        loads[list(block)] = level
        remaining = [j for j in remaining if j not in block]
        groups = [(I-block,w) for I,w in groups if I-block]
    return loads

def feasible(cols,w,x):
    # An independent transportation LP reconstructs one common energy allocation.
    edges = [(g,int(j)) for g,I in enumerate(cols) for j in I]
    a = np.zeros((len(w)+len(x),len(edges)))
    for e,(g,j) in enumerate(edges):
        a[g,e]=a[len(w)+j,e]=1.
    res = linprog(np.zeros(len(edges)),A_eq=a,b_eq=np.r_[w,x],bounds=(0,None),method='highs')
    assert res.success and np.max(abs(a@res.x-np.r_[w,x]))<2e-9
    return res.x

def tail_range(cols,w,x,k,eta):
    # A supporting plane at rounded levels supplies a global lower bound even if ties occur.
    beta = 1-eta
    phi = lambda y: 1/(1-beta*y)
    u = np.round(x,11)
    threshold = np.sort(u)[-k]
    active = (u>threshold).astype(float)
    ties = u==threshold
    active[ties] = (k-active.sum())/sum(ties)
    slope = active*beta*phi(u)**2/k
    upper = float(np.sort(phi(x))[-k:].mean())
    lower = np.sort(phi(u))[-k:].mean()-slope@u+sum(wi*np.min(slope[col]) for wi,col in zip(w,cols))
    assert -5e-13<=upper-lower<2e-9
    return upper,float(lower)

def coordinate_reference(cols,w,n):
    alloc = [np.ones(len(s))*wi/len(s) for wi,s in zip(w,cols)]
    x = np.zeros(n)
    for s,a in zip(cols,alloc):
        x[s]+=a
    for it in range(4000):
        before = x.copy()
        for g,(s,wi) in enumerate(zip(cols,w)):
            base = x[s]-alloc[g]
            order = np.sort(base)
            level = np.min((wi+order.cumsum())/np.arange(1,len(s)+1))
            alloc[g] = np.maximum(0,level-base)
            x[s] = base+alloc[g]
        gap = x@x-sum(wi*min(x[s]) for wi,s in zip(w,cols))
        if gap<1e-12 and np.max(abs(before-x))<1e-11:
            return x
    raise RuntimeError('small reference did not converge')

def main():
    rng = np.random.default_rng(320123)
    small = 0
    for n in (4,6,8):
        for _ in range(12):
            cols = [np.sort(rng.choice(n,int(rng.integers(1,n+1)),replace=False)) for g in range(n+2)]
            w = rng.dirichlet(np.ones(len(cols)))
            x = balanced(cols,w,n,ordered=False)
            np.testing.assert_allclose(x,coordinate_reference(cols,w,n),atol=1e-8,rtol=0)
            feasible(cols,w,x)
            for k in range(1,n+1):
                for eta in (.2,.35,.7):
                    tail_range(cols,w,x,k,eta)
                    small+=1
    data = json.loads((HERE/'strips.json').read_text())
    raw = {core:volume(core) for core in ('berea','bei')}
    solver = Pressure()
    out = []
    for r in data['rows']:
        mat,_ = specimen(raw[r['core']],r['core'],r['id'])
        scale,en = solver.solve(mat)
        w = np.bincount(GROUP,weights=en/scale)
        x = balanced(COLUMNS,w,32)
        feasible(COLUMNS,w,x)
        checks = [[k,eta,*tail_range(COLUMNS,w,x,k,eta)] for k in (1,4,8,16,32) for eta in (.2,.35,.7)]
        out.append(dict(core=r['core'],id=r['id'],load=x.tolist(),checks=checks))
    gap = max(abs(u-l) for r in out for k,e,u,l in r['checks'])
    rej = {c:[sum(next(l for k,e,u,l in r['checks'] if k==8 and e==.35)>t for r in out if r['core']==c)
              for t in data['thresholds'][:3]] for c in raw}
    write('lower.json',dict(small=small,rows=out,max_gap=gap,nominal_rejections=rej))
    print('arbitrary-incidence checks',small,'physical checks',len(out)*15,'max envelope gap',gap,'rejections',rej)

if __name__=='__main__':
    main()
