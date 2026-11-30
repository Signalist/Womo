"""Small per-element port matrices carry variational information to new loads."""
from dataclasses import dataclass
import numpy as np
from qualify import Field,field,intervals,risk


@dataclass
class Operator:
    strain_gram: np.ndarray
    source: np.ndarray
    work: np.ndarray
    residual_gram: np.ndarray
    roundoff: float

    def specialize(self,Z):
        cov=Z@Z.T
        strain=self.strain_gram.reshape(len(self.source),-1)@cov.ravel()
        strain=np.maximum(strain,0.)
        work=float(np.sum(self.work*cov))
        return Field(strain*self.source**2,strain,work,
                     np.sqrt(max(0.,np.sum(self.residual_gram*cov)))+self.roundoff*np.linalg.norm(Z),self.source)


def operator(c,a):
    orig=c.force
    c.force=c.sys.ports
    try:
        u=c.displacement(a)
    finally:
        c.force=orig
    phi=(u[c.sys.mesh.dofs].transpose(0,2,1)@c.sys.strain).transpose(0,2,1)
    grams=phi.transpose(0,2,1)@phi
    local=c.sys.strain@(phi*a[:,None,None])
    ids=c.sys.mesh.dofs.ravel()
    f=c.sys.ports.copy()
    for j in range(f.shape[1]):
        f[:,j]-=np.bincount(ids,local[:,:,j].ravel(),minlength=len(f))
    residual=f[c.sys.mesh.free]
    return Operator(grams,a.copy(),c.sys.ports.T@u,residual.T@residual,
                    192*np.finfo(float).eps*(np.linalg.norm(local)+np.linalg.norm(c.sys.ports)))


def independent_opt(lo,hi,j,k,tau):
    """Smallest number of perfect point queries proving the known decision."""
    n=len(j)
    if risk(j,k)<=tau:
        ans=n
        for t in np.unique(np.r_[hi,j]):
            initial=np.maximum(hi-t,0.)
            saving=initial-np.maximum(j-t,0.)
            need=initial.sum()-k*(tau-t)
            if need<=1e-11:
                return 0
            covered=np.cumsum(np.sort(saving)[::-1])
            m=np.searchsorted(covered,need-1e-11)
            if m<n:
                ans=min(ans,int(m)+1)
        return ans
    # DP over k tail slots and the number of queried cells inside those slots.
    dp=np.full((k+1,k+1),-np.inf)
    dp[0,0]=0.
    for l,v in zip(lo,j):
        old=dp.copy()
        dp[1:]=np.maximum(dp[1:],old[:-1]+l)
        dp[1:,1:]=np.maximum(dp[1:,1:],old[:-1,:-1]+v)
    return int(np.flatnonzero(dp[k]>k*tau)[0])


def choose(lo,hi,k,pending,rule):
    if rule=='upper':
        return int(np.argmax(np.where(pending,hi,-np.inf)))
    tail=np.argpartition(hi,-k)[-k:]
    eligible=tail[pending[tail]]
    if not len(eligible):
        # Roundoff-width ties around tau: obtain additional information.
        eligible=np.flatnonzero(pending)
    return int(eligible[np.argmax(hi[eligible]/np.maximum(lo[eligible],1e-30))])


def panel_query(c,rho,Z,k,tau,bank,rule,operator_feedback):
    base=1e-9+(1-1e-9)*rho**3
    young=c.maps*base
    inv=1/young
    scale=np.sqrt(inv.max(axis=1)/c.lam)
    c.Z=Z
    c.force=c.sys.ports@Z
    lo=np.zeros(len(young))
    hi=np.full(len(young),np.inf)
    pending=np.ones(len(young),bool)
    seen=[]
    def add(w):
        cell=w.specialize(Z) if operator_feedback else w
        l,h=intervals(cell,young,inv,scale,'transport')
        np.maximum(lo,l,out=lo)
        np.minimum(hi,h,out=hi)
    for w in bank:
        add(w)
    public=(lo.copy(),hi.copy())
    while risk(lo,k)<=tau<risk(hi,k) and pending.any():
        i=choose(lo,hi,k,pending,rule)
        w=operator(c,young[i]) if operator_feedback else field(c,young[i])
        seen.append(i)
        if rule=='static':
            # Point queries may learn the exact value but no other interval.
            cell=w.specialize(Z) if operator_feedback else w
            l,h=intervals(cell,young[i:i+1],inv[i:i+1],scale[i:i+1],'transport')
            lo[i],hi[i]=max(lo[i],l[0]),min(hi[i],h[0])
        else:
            add(w)
        bank.append(w)
        pending[i]=False
    return risk(hi,k)<=tau,seen,public,lo,hi,bank[-6:]
