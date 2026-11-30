"""Paid scalar probes on physically realizable, partially observed Darcy specimens."""
import argparse
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from skfem import MeshQuad, Basis, ElementQuad1, BilinearForm, LinearForm, asm
from skfem.helpers import dot, grad

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'fieldstudy'))
from volumes import volume

N=16
LOCAL=np.array([[4,-1,-2,-1],[-1,4,-1,-2],[-2,-1,4,-1],[-1,-2,-1,4]])/6
ix=np.arange((N+1)**2).reshape(N+1,N+1)
DOFS=np.stack([ix[:-1,:-1],ix[:-1,1:],ix[1:,1:],ix[1:,:-1]],axis=-1).reshape(-1,4)
FREE=ix[1:-1,1:-1].ravel()
FORCE=np.bincount(DOFS.ravel(), minlength=ix.size)/(4*N*N)
ROWS,COLS=np.repeat(DOFS,4,axis=1).ravel(),np.tile(DOFS,(1,4)).ravel()


def transform(a,i):
    return np.rot90(np.fliplr(a) if i>=4 else a,i%4)


def masks(corner_size=5):
    y,x=np.indices((N,N))
    return [(x>=13)&(y>=5)&(y<=10),(x>=N-corner_size)&(y>=N-corner_size)]


def solve(a):
    vals=(a.ravel()[:,None,None]*LOCAL).ravel()
    mat=coo_matrix((vals,(ROWS,COLS)),shape=(ix.size,ix.size)).tocsr()
    pressure=np.zeros(ix.size)
    pressure[FREE]=spsolve(mat[FREE][:,FREE],FORCE[FREE])
    u=pressure[DOFS]
    energy=(a.ravel()*np.einsum('ei,ij,ej->e',u,LOCAL,u)).reshape(a.shape)
    c=float(FORCE@pressure)
    assert abs(energy.sum()-c)<1e-12 and np.linalg.norm((mat@pressure-FORCE)[FREE])<1e-12
    return c,energy


@BilinearForm
def diffusion(u,v,w):
    return w.k*dot(grad(u),grad(v))


@LinearForm
def unit_source(v,w):
    return v


class Audit:
    def __init__(self):
        m=MeshQuad.init_tensor(np.linspace(0,1,N+1),np.linspace(0,1,N+1))
        self.b=Basis(m,ElementQuad1(),intorder=4)
        xy=np.floor(N*m.p[:,m.t].mean(axis=1)).astype(int)
        self.cell=xy[1]*N+xy[0]
        self.free=np.setdiff1d(np.arange(self.b.N),self.b.get_dofs().all())
        self.f=asm(unit_source,self.b)[self.free]

    def score(self,a):
        mat=asm(diffusion,self.b,k=a.ravel()[self.cell,None])
        return float(self.f@spsolve(mat[self.free][:,self.free],self.f))


def quantize(values):
    return np.rint(np.asarray(values)*1e6).astype(np.int64)


labels=np.arange(N*N).reshape(N,N)
ORBITS=np.stack([transform(labels,i) for i in range(8)]).min(axis=0)
ORBIT_MASKS=np.stack([ORBITS==v for v in np.unique(ORBITS)])
HALF=(ORBITS==ORBITS[2,5]) & (np.indices((N,N))[1]>=N//2)
assert HALF.sum()==4


def releases(en,scale):
    coarse=tuple(quantize((ORBIT_MASKS*en).sum(axis=(1,2))/scale).tolist())
    split=coarse+(int(quantize(en[HALF].sum()/scale)),)
    return {'pooled':coarse,'split':split,'full':tuple(quantize(en.ravel()/scale).tolist())}


def branches(states,keys):
    by={}
    for s in states:
        by.setdefault(keys[s],[]).append(s)
    return {key:tuple(v) for key,v in by.items()}


def planner(scores,yes,fixed=False):
    @lru_cache(None)
    def plan(states):
        if len({yes[s] for s in states})==1:
            return 0,None
        best=float('inf'),None
        for j,signal in enumerate(scores.T):
            parts=branches(states,signal)
            if len(parts)==1:
                continue
            cost=1+max(plan(p)[0] for p in parts.values())
            if cost<best[0]:
                best=cost,j
            if fixed:
                break
        if best[1] is None:
            raise ValueError('opposite physical verdicts are observationally indistinguishable')
        return best
    return plan


def different(states,yes):
    return next(([int(a),int(b)] for a in states for b in states if yes[a]!=yes[b]),None)


def specimen(i, raw, audit, dev=False, corner_size=5):
    start,cpu=perf_counter(),process_time()
    z=1+i*11 if dev else 12+i*11
    # Development sections use separate x crops and never enter held results.
    y=40+64*(i%4)
    x=0 if dev else 64+64*((i//4)%4)
    cut=np.asarray(raw[z,y:y+64,x:x+64])
    fraction=(cut>0).reshape(N,4,N,4).mean(axis=(1,3))
    material=.2+1.8*fraction
    coordinates=[z,y,x]
    M=masks(corner_size)
    allowed=[]
    lookup={}
    for shape in M:
        for g in range(8):
            patch=transform(shape,g)
            key=patch.tobytes()
            if key not in lookup:
                lookup[key]=len(allowed)
                allowed.append(patch)
    assert len(allowed)==8
    t=perf_counter()
    scale,base_energy=solve(material)
    library=np.array([solve(material*np.where(m,.18,1.))[0]/scale for m in allowed])
    scores=np.zeros((8,8))
    records=[]
    for g in range(8):
        records.append(releases(transform(base_energy,g),scale))
        for j,patch in enumerate(allowed):
            # Find the canonical mask that gives the laboratory action under g.
            index=next(b for b,m in enumerate(allowed) if np.array_equal(transform(m,g),patch))
            scores[g,j]=library[index]
    calibration=perf_counter()-t
    probes=[lookup[m.tobytes()] for m in M]
    action_scores=scores[:,probes]
    codes=quantize(action_scores)
    risks=action_scores.max(axis=1)
    assert np.ptp(scores.max(axis=1))==0
    # Check all nine conditions per orientation by separately numbered quadrature assembly.
    mismatch=0.
    audited_risks=[]
    for g in range(8):
        a=transform(material,g)
        mismatch=max(mismatch,abs(audit.score(a)/scale-1.))
        values=[audit.score(a*np.where(patch,.18,1.))/scale for patch in allowed]
        mismatch=max(mismatch,float(np.max(np.abs(values-scores[g]))))
        audited_risks.append(max(values[j] for j in probes))
        assert abs(max(values)-scores.max())<1e-10
    assert mismatch<1e-10
    distinct=np.unique(risks)
    thresholds=[float(distinct[0]-.01),*((distinct[1:]+distinct[:-1])/2),float(distinct[-1]+.01)]
    output=[]
    first_witness=None
    for target in thresholds:
        yes=tuple(bool(c<=target) for c in risks)
        assert yes==tuple(c<=target for c in audited_risks) and min(abs(risks-target))>2*mismatch
        policies={}
        for name,fixed in [('pooled',False),('fixed',True),('split',False),('full',False),('known',False)]:
            mode='pooled' if fixed else name
            signals=[r.get(mode,g) for g,r in enumerate(records)]
            roots=branches(range(8),signals)
            plan=planner(codes,yes,fixed)
            t=perf_counter()
            depths=[plan(root)[0] for root in roots.values()]
            # For a required depth of two, save an indistinguishable opposite-label pair for EACH first action.
            if mode=='pooled' and not fixed and max(depths)==2 and first_witness is None:
                root=next(root for root in roots.values() if plan(root)[0]==2)
                pairs=[]
                for signal in codes.T:
                    pairs.append(next(pair for p in branches(root,signal).values() if (pair:=different(p,yes))))
                first_witness=dict(target=float(target),coarse=list(signals[root[0]]),pairs=pairs,
                                   nominal_pair=different(root,yes),risk=risks.tolist(),action_codes=codes.tolist())
            planning=perf_counter()-t
            t=perf_counter()
            paths=[]
            for g in range(8):
                a=transform(material,g)
                if mode=='known':
                    root=roots[g]
                else:
                    _,en=solve(a)
                    received=releases(en,scale)[mode]
                    assert received==signals[g]
                    root=roots[received]
                path=[]
                while plan(root)[1] is not None:
                    j=plan(root)[1]
                    v,_=solve(a*np.where(M[j],.18,1.))
                    observed=int(quantize(v/scale))
                    path.append([int(j),observed])
                    root=branches(root,codes[:,j])[observed]
                assert yes[root[0]]==yes[g]
                paths.append(path)
            assert max(map(len,paths))==max(depths)
            policies[name]=dict(depth=int(max(depths)),paths=paths,nominal=0 if mode=='known' else 8,
                                member=sum(map(len,paths)),seconds=perf_counter()-t,planning=planning)
        output.append(dict(target=float(target),accept=list(yes),policies=policies))
    return dict(id=i,zyx=coordinates,crop_sha256=hashlib.sha256(cut.tobytes()).hexdigest(),scale=scale,
                actions=action_scores.tolist(),calibrated=9,calibration_seconds=calibration,audits=72,
                max_audit_error=mismatch,invariant_risk=float(scores.max()),invariant_depth=0,witness=first_witness,
                nominal_split=[r['split'][-1] for r in records],thresholds=output,
                cpu=process_time()-cpu,wall=perf_counter()-start)


if __name__=='__main__':
    opt=argparse.ArgumentParser()
    opt.add_argument('--dev',action='store_true')
    opt.add_argument('--large-corner',action='store_true',help='Reproduce the first development geometry')
    opt.add_argument('--output',type=Path,default=HERE)
    a=opt.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    raw=volume('berea')
    audit=Audit()
    if a.large_corner and not a.dev:
        opt.error('--large-corner is only defined for the development crops')
    dest=a.output/('pilot_darcy_large_corner.json' if a.large_corner else 'pilot_darcy.json' if a.dev else 'darcy.json')
    rows=json.loads(dest.read_text()) if dest.exists() else []
    assert [r['id'] for r in rows]==list(range(len(rows)))
    for i in range(len(rows),2 if a.dev else 32):
        rows.append(specimen(i,raw,audit,a.dev,6 if a.large_corner else 5))
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows,allow_nan=False))
        tmp.replace(dest)
        print(i,flush=True)
