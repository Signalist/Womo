"""A separable design majorant from the same feasible element-energy witness."""
import numpy as np
from energy import tail,observe,bounds,Witness
from elasticity import EMIN
from policies import Policy


def majorant(cat,x,indices,source):
    """Take one feasible witness per scenario and separate filtered densities."""
    mesh=cat.sys.mesh
    rho,base=cat.modulus(x)
    scaled=source/(cat.maps[indices]*base)
    elastic=(1-EMIN)*rho**3/base
    offset=scaled@(1-elastic)
    weights=(mesh.HT@(scaled*elastic/rho).T).T*x**4
    return offset,weights


def allocate(coef,dv,volume,lo,hi):
    root=np.maximum(coef/dv,1e-50)**.25
    # On each segment the volume of the clipped ray is affine.
    scale=volume/(dv@root)
    for _ in range(12):
        raw=scale*root
        trial=np.clip(raw,lo,hi)
        residual=volume-dv@trial
        if abs(residual)<2e-10*len(dv):
            return trial
        slope=dv@np.where((raw>lo)&(raw<hi),root,0.)
        if slope<1e-16:
            break
        scale=max(1e-15,scale+residual/slope)
    lower,upper=0.,max(1.,scale)
    while dv@np.clip(upper*root,lo,hi)<volume:
        upper*=2
    for _ in range(34):
        middle=(lower+upper)/2
        if dv@np.clip(middle*root,lo,hi)<volume:
            lower=middle
        else:
            upper=middle
    return np.clip((lower+upper)*.5*root,lo,hi)


def dual_step(cat,x,k,offset,A,iterations=10):
    n=len(offset)
    mesh=cat.sys.mesh
    volume=cat.sys.volume*len(x)
    lo=np.maximum(.001,x-.2)
    hi=np.minimum(1.,x+.2)
    def worst(values):
        return np.argpartition(values,-k)[-k:]
    def model(y):
        return offset+A@(y**-3)
    value=model(x)
    active=worst(value)
    best=float(value[active].mean())
    design=x
    dual=np.zeros(n)
    dual[active]=1/k
    for j in range(iterations):
        candidate=allocate(dual@A,mesh.dv,volume,lo,hi)
        values=model(candidate)
        ids=worst(values)
        top=float(values[ids].mean())
        if top<best:
            best,design=top,candidate
        gap=top-dual@values
        if gap<1e-5*max(1.,top):
            break
        # Concave dual, simplicial Frank-Wolfe step with safeguarded
        # line search via a directional derivative of the exact inner minimum.
        vertex=np.zeros(n)
        vertex[ids]=1/k
        direction=vertex-dual
        left,right=0.,1.
        for _ in range(7):
            step=(left+right)*.5
            trial=allocate((dual+step*direction)@A,mesh.dv,volume,lo,hi)
            grad=direction@model(trial)
            if grad>0:
                left=step
            else:
                right=step
        dual+=((left+right)*.5)*direction
    return design,best


class MajorPolicy:
    def __init__(self,kind,k,iterations=10):
        self.kind=kind
        self.k=k
        self.memory=[]
        self.rank=Policy(kind,k)
        self.iterations=iterations
        self.step=0

    def run(self,cat,x):
        k=self.k
        n=len(cat.maps)
        ambiguous=False
        if self.kind=='transport':
            old=self.memory
            risk,g,active,self.memory,d=tail(cat,x,k,old,variant='transport',capacity=6,return_witnesses=True)
            ambiguous=d['ambiguous']
            # Include every evaluated new field in this step (the persistent
            # six-vector cache is only for the transition between designs).
            pool=d.pop('witnesses')
            _,base=cat.modulus(x)
            energy=np.stack([w.density for w in pool])
            estimates=(1/(base*cat.maps))@energy.T
            chosen=energy[np.argmin(estimates,axis=1)]
            ids=np.arange(n)
            tailids=[w.state.index for w in active]
        elif self.kind=='full':
            ss=[cat.direct(x,i) for i in range(n)]
            vals=np.array([s.value for s in ss])
            tailids=np.argsort(-vals)[:k].tolist()
            risk=vals[tailids].mean()
            ids=np.arange(n)
            chosen=np.stack([np.sum(s.flux**2,axis=(1,2)) for s in ss])
        else:
            if self.kind=='galerkin':
                ids=self.rank.reduced(cat,x)
            elif self.kind in ['working','learn']:
                if self.step%8==0:
                    _,_,wins,_=self.rank.run(cat,x)
                    # Reuse exact active displacements already paid for by the refresh.
                elif self.kind=='learn':
                    wins=np.argsort(-(self.rank.features@self.rank.theta))[:k]
                else:
                    wins=self.rank.winners
                ids=np.array(wins)
            else:
                raise ValueError(self.kind)
            ss=(self.rank.last_active if self.kind in ('learn','working') and self.step%8==0
                else [cat.direct(x,int(i)) for i in ids])
            if self.kind=='galerkin':
                self.rank.extend(ss)
            elif self.kind=='learn' and self.step%8:
                A=self.rank.features[ids]
                P=self.rank.online_cov
                gain=np.linalg.solve(.05*np.eye(k)+A@P@A.T,A@P).T
                self.rank.theta+=gain@(np.log([s.value for s in ss])-A@self.rank.theta)
                self.rank.online_cov-=gain@A@P
            if self.kind in ['learn','working']:
                self.rank.nstep=self.step+1
            risk=np.mean([s.value for s in ss])
            tailids=ids.tolist()
            chosen=np.stack([np.sum(s.flux**2,axis=(1,2)) for s in ss])
        off,A=majorant(cat,x,ids,chosen)
        contact=np.mean(np.partition(off+A@(x**-3),-k)[-k:])
        if abs(contact/risk-1)>1e-5:
            raise ArithmeticError(('majorant contact',risk,contact))
        nx,upper=dual_step(cat,x,k,off,A,self.iterations)
        self.step+=1
        return float(risk),tailids,ambiguous,nx,float(upper)
