"""Periodic, nondimensional scalar PDE on [0, 2π); fourth-order space, RK4 in time."""
import numpy as np
from numba import njit

TAU=2*np.pi
@njit(cache=True)
def rhs(u,c,f,out):
    n=len(u);inv=n/TAU
    avg=np.mean(u) if c[6]!=0 else 0.
    for i in range(n):
        m2=u[(i-2)%n];m=u[(i-1)%n];z=u[i];p=u[(i+1)%n];p2=u[(i+2)%n]
        ux=(m2-8*m+8*p-p2)*inv/12
        lap=(-m2+16*m-30*z+16*p-p2)*inv**2/12
        flux=(m2*m2-8*m*m+8*p*p-p2*p2)*inv/24
        out[i]=c[0]*lap+c[1]*flux+c[2]*z+c[3]*z**3+c[4]*ux+c[5]*z*z+c[6]*(avg-z)+f[i]

@njit(cache=True)
def evolve(u,c,f,frame_dt,frames,substeps):
    n=len(u);v=u.copy();h=frame_dt/substeps
    k1=np.empty(n);k2=np.empty(n);k3=np.empty(n);k4=np.empty(n)
    data=np.empty((frames+1,n));data[0]=u
    for frame in range(frames):
        for _ in range(substeps):
            rhs(v,c,f,k1);rhs(v+h*.5*k1,c,f,k2);rhs(v+h*.5*k2,c,f,k3);rhs(v+h*k3,c,f,k4)
            v+=h*(k1+2*k2+2*k3+k4)/6
        data[frame+1]=v
    return data

def coordinates(n):return TAU*np.arange(n)/n

def initial(design,n):
    a,b,c,d,e,f=design
    x=coordinates(n)
    return (.48*(2*a-1)+(.25+.75*b)*np.sin(x+TAU*c)
            +.55*(2*d-1)*np.cos(2*x+TAU*e)+.35*(2*f-1)*np.sin(3*x+TAU*d))

def rel(pred,truth):
    return float(np.linalg.norm(pred-truth)/max(np.linalg.norm(truth),1e-12))
