"""Exact discrete RK4 transpose and box-constrained, matrix-free Gauss–Newton.
PyTorch scalar reverse AD independently checks and times the gradient.
"""
from time import perf_counter
import numpy as np
from numba import njit
from scipy.sparse.linalg import LinearOperator
from scipy.optimize import lsq_linear
from common import basis,dt,goal,rollout,cost
from response import jet_rhs,tangent
from audit import write_rows,bounded

@njit(cache=True)
def tape(u,a,hold):
    sub=16*hold
    delta=dt/16
    v=u.copy().reshape(1,-1)
    z=np.empty((len(a),sub,4,len(u)))
    ys=np.empty((len(a),len(u)))
    for j,act in enumerate(a):
        f=(act@basis).reshape(1,-1)
        ks=np.empty((4,1,len(u)))
        for s in range(sub):
            z[j,s,0]=v[0]
            for k in range(4):
                jet_rhs(z[j,s,k].reshape(1,-1),f,ks[k])
                if k<3:z[j,s,k+1]=v[0]+(delta if k==2 else delta*.5)*ks[k,0]
            v+=(delta/6)*(ks[0]+2*ks[1]+2*ks[2]+ks[3])
        ys[j]=v[0]
    return z,ys

@njit(cache=True)
def transpose_rhs(u,z):
    n=len(u);inv=n/(2*np.pi)
    out=np.empty(n)
    for i in range(n):
        a,b,c,d=z[(i-2)%n],z[(i-1)%n],z[(i+1)%n],z[(i+2)%n]
        out[i]=.06*(-a+16*b-30*z[i]+16*c-d)*inv**2/12+u[i]*(a-8*b+8*c-d)*inv/12
    return out

@njit(cache=True)
def pullback(stages,weights):
    h,sub,_,n=stages.shape
    p=np.zeros(n);gradient=np.zeros((h,2));delta=dt/16
    for j in range(h-1,-1,-1):
        p+=weights[j]
        for s in range(sub-1,-1,-1):
            start=p.copy()
            grad=np.zeros(n)
            child=np.zeros(n)
            for k in range(3,-1,-1):
                mult=1. if k==0 or k==3 else 2.
                bar=(delta*mult/6)*start+child
                grad+=bar
                v=transpose_rhs(stages[j,s,k],bar)
                p+=v
                child=(delta if k==3 else delta*.5)*v
            gradient[j]+=basis@grad
    return gradient

def torch_gradient(u,a,hold,weight):
    import torch
    def array(x):return torch.tensor(x,dtype=torch.float64)
    acts=array(a).requires_grad_()
    modes=array(basis);v=array(u);delta=dt/16
    def rhs(v,f):
        m2,m,p,p2=[torch.roll(v,i) for i in (2,1,-1,-2)]
        inv=len(u)/(2*np.pi)
        return .06*(-m2+16*m-30*v+16*p-p2)*inv**2/12-(m2*m2-8*m*m+8*p*p-p2*p2)*inv/24+f
    vals=[]
    for act in acts:
        f=act@modes
        for _ in range(16*hold):
            k1=rhs(v,f);k2=rhs(v+.5*delta*k1,f)
            k3=rhs(v+.5*delta*k2,f);k4=rhs(v+delta*k3,f)
            v=v+(delta/6)*(k1+2*k2+2*k3+k4)
        vals.append(v)
    return torch.autograd.grad((torch.stack(vals)*array(weight)).sum(),acts)[0].numpy()

def compare(seed,h,hold):
    u,t,actions=goal(seed,'burgers',hold)
    a=.7*actions[:h]
    tic=perf_counter();states,y=tape(u,a,hold);tape_ms=(perf_counter()-tic)*1000
    w=np.full(h,dt*hold);w[-1]+=1
    w=np.sqrt(w/len(u))[:,None]
    reg=np.sqrt(.002*dt*hold)
    calls=[0,0]
    def mv(v):
        calls[0]+=1
        v=np.asarray(v).reshape(a.shape)
        jv=tangent(u,a,hold,directions=v[None])[1]
        return np.r_[(w*jv).ravel(),reg*v.ravel()]
    def rmv(v):
        calls[1]+=1
        v=np.asarray(v).ravel()
        return pullback(states,w*v[:y.size].reshape(y.shape)).ravel()+reg*v[y.size:]
    mat=LinearOperator((y.size+a.size,a.size),matvec=mv,rmatvec=rmv,dtype=float)
    rhs=np.r_[((t[:h]-y)*w).ravel(),-reg*a.ravel()]
    tic=perf_counter()
    shift=lsq_linear(mat,rhs,bounds=(-1-a.ravel(),1-a.ravel()),tol=1e-9,lsmr_tol=1e-12).x
    solve_ms=(perf_counter()-tic)*1000
    jac=tangent(u,a,hold)[1:]
    dense=bounded(u,t[:h],a,y,jac,hold)
    delta=np.max(abs(shift-dense.ravel()))
    assert delta<3e-5
    scalar=2*w*w*(y-t[:h])
    tic=perf_counter();vjp=pullback(states,scalar);vjp_ms=(perf_counter()-tic)*1000
    tic=perf_counter();g=torch_gradient(u,a,hold,scalar);ad_ms=(perf_counter()-tic)*1000
    np.testing.assert_allclose(vjp,g,atol=1e-10)
    np.testing.assert_allclose(g.ravel(),(jac*scalar).sum(axis=(1,2)),atol=1e-10)
    return dict(seed=seed,h=h,hold=hold,tape_ms=tape_ms,vjp_ms=vjp_ms,torch_reverse_ms=ad_ms,
                matrixfree_solve_ms=solve_ms,jvp_calls=calls[0],vjp_calls=calls[1],
                shift_max_diff=delta,grad_max_diff=np.max(abs(vjp-g)))
if __name__=='__main__':
    print('cold',compare(650087,3,1),flush=True)
    write_rows('adjoint.csv',(compare(s,h,k) for s in range(650100,650104) for h in (3,6) for k in (1,3)))

