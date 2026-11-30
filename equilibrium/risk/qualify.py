"""Decide a finite tail constraint using scalar or physical scenario feedback."""
from dataclasses import dataclass
import numpy as np
from energy import coercivity


def risk(values,k):
    return float(np.partition(values,-k)[-k:].mean())


@dataclass
class Field:
    dual: np.ndarray
    primal: np.ndarray
    work: float
    resid: float
    reference: np.ndarray


def field(cat,young):
    u=cat.displacement(young)
    strain=(u[cat.sys.mesh.dofs].transpose(0,2,1)@cat.sys.strain).transpose(0,2,1)
    primal=np.einsum('ekl,ekl->e',strain,strain)
    flux=young[:,None,None]*strain
    local=(cat.sys.strain@flux)
    dofs=cat.sys.mesh.dofs.ravel()
    err=cat.force.copy()
    for col in range(err.shape[1]):
        err[:,col]-=np.bincount(dofs,local[:,:,col].ravel(),minlength=len(err))
    rounding=128*np.finfo(float).eps*(np.linalg.norm(local)+np.linalg.norm(cat.force))
    return Field(primal*young**2,primal,float(np.sum(cat.force*u)),
                 float(np.linalg.norm(err[cat.sys.mesh.free])+rounding),young.copy())


def intervals(w,young,inv,scale,kind):
    # Scaled potential energy lower bound; residual-corrected complementary upper.
    if kind=='ratio':
        reference_energy=w.primal@w.reference
        ratio=young/w.reference
        low=(w.work**2/reference_energy)/ratio.max(axis=1)
        raw=(w.dual@(1/w.reference))/ratio.min(axis=1)
    else:
        low=w.work**2/(young@w.primal)
        raw=inv@w.dual
    return low*(1-1e-10)-1e-11,(np.sqrt(np.maximum(raw,0))*(1+1e-10)+w.resid*scale)**2+1e-11


class Judge:
    def __init__(self,kind):
        self.kind=kind
        self.memory=[]

    def check(self,cat,rho,k,target,ordering):
        base=1e-9+(1-1e-9)*rho**3
        young=cat.maps*base
        n=len(young)
        lo=np.zeros(n)
        hi=np.full(n,np.inf)
        seen=[]
        best_order=np.zeros(n,dtype=int)
        best_order[np.asarray(ordering)]=np.arange(n)
        if self.kind=='direct':
            for i in ordering:
                u=cat.displacement(young[i])
                lo[i]=hi[i]=np.sum(u*cat.force)
                seen.append(int(i))
                if risk(lo,k)>target:
                    break
            return risk(lo,k)<=target,lo,hi,seen
        inv=1/young
        scale=np.sqrt(inv.max(axis=1)/cat.lam)
        def add(w):
            l,h=intervals(w,young,inv,scale,self.kind)
            np.maximum(lo,l,out=lo)
            np.minimum(hi,h,out=hi)
        for w in self.memory:
            add(w)
        pending=np.ones(n,dtype=bool)
        fields=[]
        while risk(lo,k)<=target<risk(hi,k) and pending.any():
            if not seen:
                i=int(ordering[0])
            else:
                i=int(np.argmax(np.where(pending,hi,-np.inf)))
            w=field(cat,young[i])
            fields.append(w)
            seen.append(i)
            pending[i]=False
            if self.kind in ('transport','ratio','cold') or len(seen)==1:
                add(w)
            else:
                l,h=intervals(w,young[i:i+1],inv[i:i+1],scale[i:i+1],self.kind)
                lo[i],hi[i]=max(lo[i],l[0]),min(hi[i],h[0])
        if self.kind!='cold':
            self.memory=(self.memory+fields)[-6:]
        if risk(lo,k)<=target<risk(hi,k):
            return None,lo,hi,seen
        return risk(hi,k)<=target,lo,hi,seen
