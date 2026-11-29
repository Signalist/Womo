import json
from pathlib import Path
import numpy as np
from control_env import advance,basis,coef,stream
from physics import initial,coordinates
from models import features as old_features,linear as old_linear
from scipy.optimize import lsq_linear
root=Path(__file__).resolve().parent
old=root.parent/'research_v2'/'task_05_10'
p1=root/'path_01_budgeted_planning';p2=root/'path_02_decision_relevant_response'
n=64;dt=.12;k=np.arange(33);mask=k<=12
ac=np.array([.06,0.,.85,-.85,0.,0.,0.])
def save(p,data):Path(p).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def numeric(u,a,family,hold):
    return advance(np.ascontiguousarray(u),np.ascontiguousarray(a),coef if family=='burgers' else ac,basis,dt*hold,16*hold)
def prior(u,a,family,h=dt,center=None):
    if family=='burgers' and h==dt and center is None:return old_linear(u,a)
    mean=u.mean(-1,keepdims=True) if center is None else center
    rate=-.06*k**2+(-1j*mean*k if family=='burgers' else .85-2.55*mean**2)
    f=a@basis+(0 if family=='burgers' else 1.7*mean**3)
    integ=np.full_like(rate,h);np.divide(np.expm1(h*rate),rate,out=integ,where=abs(rate)>1e-12)
    return np.fft.irfft(np.exp(h*rate)*np.fft.rfft(u)+integ*np.fft.rfft(f),n=n)
def feature(u,a,affine,seed):
    if seed==927:return old_features(u,a,affine)
    s=np.fft.rfft(u)*np.exp(-.06*dt*k*k)*mask;v=np.fft.irfft(s);vx=np.fft.irfft(1j*k*s);cent=v-v.mean(-1,keepdims=True)
    states=np.stack([v,vx/2,cent,cent*vx],axis=-1);actions=(a[:,:,None]*basis).transpose(0,2,1)
    ws,wa,b=projection(seed);z=states@ws+b;v=actions@wa
    ph=np.tanh(z)+(1-np.tanh(z)**2)*v if affine else np.tanh(z+v)
    return np.concatenate([np.ones_like(ph[...,:1]),states,actions,ph],axis=-1)
from functools import lru_cache
@lru_cache(None)
def projection(seed):
    g=np.random.default_rng(seed);return g.normal(0,.54,(4,16)),g.normal(0,.65,(2,16)),g.normal(0,.35,16)
def rollout(u,a,family,hold,method,seed=927,w=None):
    state=np.broadcast_to(u,(len(a),n)).copy();states=[]
    for act in a.transpose(1,0,2):
        if method=='numeric':state=numeric(state,act,family,hold)
        elif method=='linear':state=prior(state,act,family,dt*hold)
        elif method.startswith('segment_'):
            phi=feature(state,act,method=='segment_affine',seed)
            state=prior(state,act,family,dt*hold)+dt*hold*np.fft.irfft(np.fft.rfft(phi@w)*mask)
        else:
            for _ in range(hold):
                phi=feature(state,act,method=='affine',seed)
                state=prior(state,act,family)+dt*np.fft.irfft(np.fft.rfft(phi@w)*mask)
        states.append(state)
    return np.stack(states,axis=1)
def goal(seed,family,hold):
    u=initial(stream(seed,1).random(6),n);g=stream(seed,3)
    a=g.choice([-1.,1.],(6,2))*g.uniform(.35,.95,(6,2))
    return u,rollout(u,a[None],family,hold,'numeric')[0],a
def cost(y,a,target,hold,terminal=1):
    err=np.mean((y-target)**2,axis=-1)
    return dt*hold*(err+.002*np.sum(a*a,axis=-1)).sum(-1)+terminal*err[:,-1]
def classical(u,target,family,hold,terminal):
    h=len(target);a=np.zeros((1+2*h,h,2));a[1:]=np.eye(2*h).reshape(-1,h,2)
    state=np.broadcast_to(u,(len(a),n)).copy();states=[]
    for act in a.transpose(1,0,2):
        state=prior(state,act,family,dt*hold,u.mean());states.append(state)
    y=np.stack(states,axis=1);w=np.full(h,dt*hold);w[-1]+=terminal;w=np.sqrt(w/n)[:,None]
    X=((y[1:]-y[:1])*w).reshape(2*h,-1).T
    X=np.vstack([X,np.eye(2*h)*np.sqrt(.002*dt*hold)])
    b=np.r_[((target-y[0])*w).ravel(),np.zeros(2*h)]
    return lsq_linear(X,b,bounds=(-1,1),tol=1e-8).x.reshape(h,2)
def bank(seed,step,num,h,warm=None,offset=0):
    g=stream(seed,100+step+20*offset)
    a=g.uniform(-1,1,(num,h,2))
    if warm is not None:
        a[::2]=np.clip(warm+.45*g.normal(size=a[::2].shape),-1,1);a[0]=warm
    if num>1:a[1]=0.
    return a
def rank_stats(v,ref):
    from scipy.stats import spearmanr
    ids=np.argsort(v);truth=np.argsort(ref);k=min(4,len(v));elite=truth[:k]
    flips=np.mean([v[i]>v[j] for k0,i in enumerate(elite) for j in elite[k0+1:]])
    return dict(rank=float(spearmanr(v,ref).statistic) if np.ptp(v)>1e-14 else 0.,gap=float(ref[truth[1]]-ref[truth[0]]),regret=float(ref[ids[0]]-ref.min()),elite_regret=float(ref[ids[:k]].mean()-ref[elite].mean()),elite_miss=1-len(set(ids[:k])&set(elite))/k,flip=float(flips),elite_mae=float(abs(v[elite]-ref[elite]).mean()))
def summarize_episode(y,a,target,hold,term):
    err=np.mean((y-target)**2,axis=-1);failed=bool(not np.isfinite(y).all() or np.max(abs(y))>10)
    return dict(J=100. if failed else float(cost(y[None],a[None],target,hold,term)[0]),energy=float(dt*hold*np.sum(a*a)),terminal=float(np.sqrt(err[-1])),success=bool(not failed and err[-1]<=.07**2 and err.mean()<=.01),failed=failed)
