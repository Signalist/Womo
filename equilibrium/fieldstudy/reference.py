"""Independent cell-centred flux stencil; no graph, reduced plates or tree flow."""
import numpy as np
from scipy.sparse.linalg import LinearOperator,cg
from volumes import PROPERTIES


def effective(image,name):
    k=np.take(PROPERTIES[name],image)
    n=len(k)
    coeff=[]
    diag=np.zeros_like(k)
    for axis in range(3):
        x=np.moveaxis(k,axis,0)
        den=x[:-1]+x[1:]
        face=np.divide(2*x[:-1]*x[1:],den,out=np.zeros_like(den),where=den>0)
        coeff.append(face)
        d=np.moveaxis(diag,axis,0)
        d[:-1]+=face
        d[1:]+=face
    def flux(v):
        result=np.zeros_like(v)
        for axis,face in enumerate(coeff):
            f=face*np.diff(np.moveaxis(v,axis,0),axis=0)
            dest=np.moveaxis(result,axis,0)
            dest[:-1]-=f
            dest[1:]+=f
        return result
    v=np.zeros_like(k)
    v[-1]=1.
    rhs=-flux(v)[1:-1].ravel()
    def matvec(x):
        t=np.zeros_like(k)
        t[1:-1]=x.reshape(n-2,n,n)
        return flux(t)[1:-1].ravel()
    m=len(rhs)
    degree=diag[1:-1].ravel()
    pre=np.divide(1.,degree,out=np.ones(m),where=degree>0)
    x,info=cg(LinearOperator((m,m),matvec,dtype=float),rhs,
              M=LinearOperator((m,m),lambda u:pre*u,dtype=float),rtol=1e-10,atol=1e-14,maxiter=6000)
    if info:
        raise ArithmeticError('Independent stencil solve did not converge')
    v[1:-1]=x.reshape(n-2,n,n)
    # Dirichlet power is stable even if the two plate-connected components are disjoint.
    power=sum(np.sum(g*np.diff(np.moveaxis(v,a,0),axis=0)**2) for a,g in enumerate(coeff))
    return float(power*(n-1)/n**2)
