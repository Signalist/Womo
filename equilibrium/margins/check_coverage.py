"""Check the combinatorial reduction, interval optimizer and connected Darcy safeguards."""
import itertools
import json
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from coverage import OrderedCover
from service import HERE,volume
from strip_model import COLUMNS,GROUP,K,MAPS,N,WEAK,Pressure,Reference,specimen,tail

def subset_upper(cols,mass,n,k,weak,source=-1):
    best = -np.inf
    for tail_set in itertools.combinations(range(n),k):
        total = 0.
        for group,w in zip(cols,mass):
            total += w*max((weak if e==source else 1.)*(1+(1/weak-1)/k*(e in tail_set)) for e in group)
        best = max(best,total)
    return best

def test_small():
    graph_count = 0
    edges = list(itertools.combinations(range(4),2))
    for flags in itertools.product([False,True],repeat=len(edges)):
        selected = [e for yes,e in zip(flags,edges) if yes]
        if not selected:
            continue
        m = len(selected)
        for k in range(1,5):
            cover = max(sum(any(v in s for v in edge) for edge in selected)
                        for s in itertools.combinations(range(4),k))
            series = 0.
            for placement in itertools.product(*selected):
                # Per-vertex true compliance in a unit-load series network.
                response = 1+np.bincount(placement,minlength=4)/m
                series = max(series,float(np.sort(response)[-k:].mean()))
            np.testing.assert_allclose(series,1+cover/(m*k),atol=1e-13,rtol=0)
        graph_count+=1
    rng = np.random.default_rng(320121)
    cases = 0
    for n in (2,5,8):
        bounds = np.sort(rng.integers(0,n,size=(12,2)),axis=1)
        cols = [np.arange(i,j+1) for i,j in bounds]+[np.array([n-1])]
        mass = rng.dirichlet(np.ones(len(cols)))
        for source in range(-1,n):
            obj = OrderedCover(cols,n,source)
            for k in range(1,n+1):
                expected = subset_upper(cols,mass,n,k,.35,source)
                np.testing.assert_allclose(obj.value(mass,k,.35),expected,atol=1e-12,rtol=0)
                cases+=1
    print(f'{graph_count} nonempty labeled graphs x 4 tail sizes; {cases} exhaustive interval/source cases.')

def exact_mip(mass,source):
    # Independent assignment formulation. Each group may claim one selected scenario's bonus.
    entries = []
    base = 0.
    for g,col in enumerate(COLUMNS):
        unit = np.array([WEAK if int(v)==source else 1. for v in col])
        base += mass[g]*unit.max()
        for v,z in zip(col,unit):
            benefit = mass[g]*max(0.,z*(1+(1/WEAK-1)/K)-unit.max())
            if benefit>0:
                entries.append((g,int(v),benefit))
    q = len(entries)
    rows,cols,values = [],[],[]
    def add(row,col,value):
        rows.append(row)
        cols.append(col)
        values.append(value)
    for j in range(N):
        add(0,j,1.)
    for i,(g,j,_) in enumerate(entries):
        add(1+g,N+i,1.)
        add(1+len(COLUMNS)+i,N+i,1.)
        add(1+len(COLUMNS)+i,j,-1.)
    matrix = coo_matrix((values,(rows,cols)),shape=(1+len(COLUMNS)+q,N+q)).tocsr()
    upper = np.r_[K,np.ones(len(COLUMNS)),np.zeros(q)]
    loss = np.r_[np.zeros(N),[-v for g,j,v in entries]]
    sol = milp(loss,integrality=np.r_[np.ones(N),np.zeros(q)],bounds=Bounds(0,1),
               constraints=LinearConstraint(matrix,-np.inf,upper),options={'mip_rel_gap':1e-10})
    assert sol.success
    return base-sol.fun

def test_physical():
    data = json.loads((HERE/'strips.json').read_text())
    solver,reference = Pressure(),Reference()
    volumes = {core:volume(core) for core in ('berea','bei')}
    nmip = 0
    for r in data['rows']:
        mat,meta = specimen(volumes[r['core']],r['core'],r['id'])
        assert meta['sha256']==r['sha256'] and meta['zyx']==r['zyx']
        scale = reference.score(mat)
        audited = np.array([reference.score(mat*m)/scale for m in MAPS])
        np.testing.assert_allclose(audited,r['truth'],atol=1e-11,rtol=0)
        for methods,target in zip(r['runs'],data['thresholds']):
            risk = tail(audited)
            for arm,run in methods.items():
                assert run['yes']==(risk<=target)
                for idx,lo,hi,c in run['path']:
                    assert abs(c-(1 if idx<0 else audited[idx]))<1e-11 and lo-1e-11<=risk<=hi+1e-11
                _,lo,hi,_=run['path'][-1]
                assert lo>target or hi<=target
            p = [v[0] for v in methods['ordered']['path']]
            assert p==[v[0] for v in methods['regional']['path']][:len(p)]
        if r['id'] in (0,8,16,24,31):
            for idx in (-1,0,1,15,31):
                c,en = solver.solve(mat if idx<0 else mat*MAPS[idx])
                mass = np.bincount(GROUP,weights=en/scale)
                np.testing.assert_allclose(OrderedCover(COLUMNS,N,idx).value(mass,K,WEAK),
                                           exact_mip(mass,idx),atol=1e-7,rtol=0)
                nmip+=1
    print(f'64 sections x 33 independent physical checks; all 2,304 acquisition traces; {nmip} MILP comparisons.')

if __name__=='__main__':
    import sys
    test_small()
    if '--small' not in sys.argv:
        test_physical()
