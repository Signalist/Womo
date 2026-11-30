"""Fit a coarse physical observer using labeled state transitions in TRAIN only.
Gain labels and switching times are never used to fit or deploy the observer.
"""
import numpy as np
from world import N, DT, SIGMA, grid, forcing

def features(x,action,system):
    u=x[...,0,:]
    dx=2*np.pi/N
    lap=lambda y:(np.roll(y,1,-1)+np.roll(y,-1,-1)-2*y)/dx**2
    source=action[...,None]*forcing(grid(N))
    if system=='burgers':
        flux=(np.roll(u**2,-1,-1)-np.roll(u**2,1,-1))/(4*dx)
        return [[lap(u),flux,source]]
    v=x[...,1,:]
    return [[lap(u),u,u**3,v,source,source*u],[lap(v),u,v]]

def fit(system):
    with np.load(f'data/{system}_train.npz') as z:
        x=z['x'].astype(float)
        a=z['a']
    # Integral midpoint fit; batch covariance of initial states supplies cross-terms.
    mid=(x[:,1:]+x[:,:-1])/2
    rate=np.diff(x,axis=1)/DT
    coeff=[]
    for j,cols in enumerate(features(mid,a,system)):
        d=np.stack(cols,-1).reshape(-1,len(cols))
        coeff.append(np.linalg.lstsq(d,rate[:,:,j,:].ravel(),rcond=None)[0])
    init=x[:,0].reshape(len(x),-1)
    out=dict(initial=init.mean(0),cov=np.cov(init.T),u=coeff[0],bound=1.25*abs(x).max())
    if len(coeff)>1:out['v']=coeff[1]
    np.savez(f'results/{system}_fit.npz',**out)

class Physics:
    def __init__(self,system):
        self.system=system
        with np.load(f'results/{system}_fit.npz') as z:
            self.coef=z['u']
            self.bound=float(z['bound'])
            self.v=z['v'] if 'v' in z else None
            self.init=z['initial']
            self.P=z['cov']
        self.dim=len(self.init)
        self.f=forcing(grid(N))
        eye=np.eye(N)
        dx=2*np.pi/N
        self.L=(np.roll(eye,-1,0)+np.roll(eye,1,0)-2*eye)/dx**2
        self.D=(np.roll(eye,-1,0)-np.roll(eye,1,0))/(2*dx)
        self.prior=self.coef[-1 if system=='burgers' else -2]
    def drift(self,x,a):
        u=x[:,:N]
        g=x[:,-1:]
        d=a[:,None]*self.f
        w=self.coef
        if self.v is None:
            du=w[0]*(u@self.L.T)+w[1]*.5*((u**2)@self.D.T)+g*d
            return np.column_stack((du,np.zeros(len(x))))
        v=x[:,N:-1]
        q=self.v
        du=w[0]*(u@self.L.T)+w[1]*u+w[2]*u**3+w[3]*v+g*d*(1+w[5]/w[4]*u)
        dv=q[0]*(v@self.L.T)+q[1]*u+q[2]*v
        return np.column_stack((du,dv,np.zeros(len(x))))
    def jac(self,x,a):
        u=x[:,:N]
        d=a[:,None]*self.f
        w=self.coef
        j=np.zeros((len(x),self.dim+1,self.dim+1))
        ii=np.arange(N)
        if self.v is None:
            j[:,:N,:N]=w[0]*self.L+w[1]*self.D*u[:,None,:]
            j[:,:N,-1]=d
        else:
            q=self.v
            j[:,:N,:N]=w[0]*self.L
            j[:,ii,ii]+=w[1]+3*w[2]*u**2+x[:,-1:]*d*w[5]/w[4]
            j[:,ii,N+ii]=w[3]
            j[:,N+ii,ii]=q[1]
            j[:,N:-1,N:-1]=q[0]*self.L+np.eye(N)*q[2]
            j[:,:N,-1]=d*(1+w[5]/w[4]*u)
        return j
    def step(self,x,a,linearize=False):
        mid=x+.5*DT*self.drift(x,a)
        out=x+DT*self.drift(mid,a)
        inside=(abs(out[:,:-1])<self.bound)
        out[:,:-1]=np.clip(out[:,:-1],-self.bound,self.bound)
        if not linearize:return out
        eye=np.eye(self.dim+1)
        J=eye+DT*self.jac(mid,a)@(eye+.5*DT*self.jac(x,a))
        J[:,:-1]*=inside[...,None]
        return out,J

def local_gain(values,masks,actions,phys,order=1,tau=.035,pooled=False):
    # Each channel/location gets its own intercept and slow trend. The residualized
    # action integral is orthogonal to those nuisance directions. Histories only.
    b,t,n=values.shape
    integrated=np.concatenate([np.zeros((b,1)),DT*np.cumsum(actions,axis=1)],axis=1)
    m=masks.astype(float)
    s=m.sum(1)
    ybar=(values*m).sum(1)/s.clip(1)
    amp=phys.f if phys.v is None else phys.f*(1+phys.coef[5]/phys.coef[4]*ybar)
    design=integrated[:,:,None]*amp.reshape(-1,1,n)
    r=design.copy()
    if not pooled:
        r=r-(design*m).sum(1)[:,None]/s.clip(1)[:,None]
        if order:
            times=np.arange(t)[None,:,None]
            v=times-(times*m).sum(1)[:,None]/s.clip(1)[:,None]
            slope=(m*r*v).sum(1)/(m*v*v).sum(1).clip(1e-12)
            r-=slope[:,None]*v
    else:
        # A point estimate that ignores unknown offsets, used in the analytic test.
        r=np.broadcast_to(r,values.shape)
    precision=(m*r*r).sum((1,2))
    score=(m*r*(values-design*phys.prior)).sum((1,2))
    return phys.prior+score/(precision+(tau/.43)**2),precision

class Filter:
    def __init__(self,phys,batch,method='joint',q=.05,qx=.012,beta=.35,window=16,tau=.035):
        self.phys=phys
        self.method=method
        self.q=q
        self.qx=qx
        self.beta=beta
        self.window=window
        self.tau=tau
        self.clips=np.zeros(batch,int)
        self.obs=[]
        self.masks=[]
        self.actions=[]
        self.x=np.tile(np.r_[phys.init,phys.prior],(batch,1))
        self.p=np.zeros((batch,phys.dim+1,phys.dim+1))
        self.p[:,:-1,:-1]=phys.P+np.eye(phys.dim)*.0005
        if method in ('joint','partial','info'):
            self.p[:,-1,-1]=.43**2
    def update(self,values,mask,prev):
        b,d=self.x.shape
        if prev is not None:
            self.actions.append(prev)
            self.x,j=self.phys.step(self.x,prev,True)
            self.p=j@self.p@j.transpose(0,2,1)
            self.p[:,np.arange(d-1),np.arange(d-1)]+=self.qx**2
            if self.method in ('joint','partial','info'):
                self.p[:,-1,-1]+=self.q**2
        self.obs.append(values)
        self.masks.append(mask)
        # Rows may have different placements, but the sensor count is fixed by protocol.
        ix=np.where(mask)[1].reshape(b,-1)
        idx=np.arange(b)[:,None]
        ph=self.p[idx,ix,:].transpose(0,2,1)
        s=self.p[idx[:,:,None],ix[:,:,None],ix[:,None,:]]+np.eye(ix.shape[1])*SIGMA**2
        k=np.linalg.solve(s,ph.transpose(0,2,1)).transpose(0,2,1)
        if self.method in ('profile','info'):
            w=min(len(self.obs),self.window)
            ac=np.stack(self.actions[-(w-1):],1) if w>1 else np.empty((b,0))
            g,precision=local_gain(np.stack(self.obs[-w:],1),np.stack(self.masks[-w:],1),ac,self.phys,tau=self.tau)
            if self.method=='info':
                k[:,-1]*=(precision/(precision+(self.tau/.43)**2))[:,None]
        if self.method=='partial':
            k[:,-1]*=self.beta
        residual=(values[idx,ix]-self.x[idx,ix])[:,:,None]
        self.x+=(k@residual)[:,:,0]
        # Joseph covariance in expanded form works for both full and restricted gains.
        c=k@ph.transpose(0,2,1)
        self.p+=k@s@k.transpose(0,2,1)-c-c.transpose(0,2,1)
        self.p=(self.p+self.p.transpose(0,2,1))*.5
        if self.method=='profile':
            self.x[:,-1]=g
        self.x[:,-1]=self.x[:,-1].clip(-.5,2.8)
        inside=abs(self.x[:,:-1])<self.phys.bound
        self.clips+=(~inside).any(1)
        self.x[:,:-1]=self.x[:,:-1].clip(-self.phys.bound,self.phys.bound)
        self.p[:,:-1]*=inside[:,:,None]
        self.p[:,:,:-1]*=inside[:,None,:]
    def forecast(self,plan):
        x=self.x.copy()
        forecast=[]
        for a in plan.T:
            x=self.phys.step(x,a)
            forecast.append(x[:,:-1].reshape(len(x),-1,N).copy())
        return forecast

if __name__=='__main__':
    for sys in ('burgers','reaction'):fit(sys)
