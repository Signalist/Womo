"""Classical common-preconditioner residual enclosure for finite risk."""
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky_banded,cho_solve_banded
from qualify import risk


def pcg_check(c,rho,k,target,order):
    m=c.sys.mesh
    b=c.banded
    base=1e-9+(1-1e-9)*rho**3
    ab=np.bincount(b.slots,b.coeff*base[b.element],minlength=np.prod(b.shape)).reshape(b.shape,order='F')
    chol=cholesky_banded(ab,lower=True,check_finite=False,overwrite_ab=True)
    # CG algebra lives in the usual sparse free-dof ordering.
    inv=np.full(len(c.force),-1)
    inv[m.free]=np.arange(len(m.free))
    perm=inv[b.free]
    f=c.force[m.free]
    def pre(r):
        z=np.empty_like(r)
        z[perm]=cho_solve_banded((chol,True),r[perm],check_finite=False)
        return z
    u0=pre(f)
    u=np.zeros_like(c.force)
    u[m.free]=u0
    strain=(u[m.dofs].transpose(0,2,1)@c.sys.strain).transpose(0,2,1)
    en=np.sum(strain**2,axis=(1,2))
    work=np.sum(f*u0)
    young=c.maps*base
    lo=work**2/(young@en)*(1-1e-9)
    # Nominal solve residual is corrected with the same coercivity.
    local=c.sys.strain@(strain*base[:,None,None])
    err=c.force.copy()
    for j in range(f.shape[1]):
        err[:,j]-=np.bincount(m.dofs.ravel(),local[:,:,j].ravel(),minlength=len(err))
    eps=np.linalg.norm(err[m.free])+128*np.finfo(float).eps*(np.linalg.norm(local)+np.linalg.norm(c.force))
    hi=(np.sqrt((1/young)@(en*base**2))*(1+1e-9)+eps/np.sqrt(c.lam*young.min(axis=1)))**2
    states={}
    tri=1
    while risk(lo,k)<=target<risk(hi,k):
        top=np.argpartition(hi,-k)[-k:]
        i=int(top[np.argmax(hi[top]/lo[top])])
        if i not in states:
            vals=np.bincount(m.scatter,m.coeff*young[i,m.element])
            K=sparse.csc_matrix((vals,m.indices,m.indptr),shape=(len(f),)*2).tocsr()
            x=u0.copy()
            r=f-K@x
            z=pre(r)
            tri+=1
            p=z
            rz=np.sum(r*z,axis=0)
        else:
            K,x,r,p,rz=states[i]
        Kp=K@p
        alpha=rz/np.maximum(np.sum(p*Kp,axis=0),1e-100)
        x=x+p*alpha
        # Recompute residual for the actual iterate used in the certificate.
        r=f-K@x
        z=pre(r)
        tri+=1
        new=np.sum(r*z,axis=0)
        lower=np.sum(x*(f+r))
        rem=new.sum()
        lo[i]=max(lo[i],(lower+rem/c.maps[i].max())*(1-1e-9))
        hi[i]=min(hi[i],(lower+rem/c.maps[i].min())*(1+1e-9))
        p=z+p*(new/np.maximum(rz,1e-100))
        states[i]=(K,x,r,p,new)
        if tri>500:
            raise ArithmeticError('indistinguishable PCG threshold')
    return risk(hi,k)<=target,1,tri
