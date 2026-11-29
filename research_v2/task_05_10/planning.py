"""Planners see the current state, public target window and shared search draws."""
import numpy as np
from scipy.optimize import lsq_linear
from control_env import cfg,cost,dt,n
from models import linear,predict

def rollout(method,u,actions,weights):
    v=np.broadcast_to(u,(len(actions),n)).copy();path=[]
    for a in actions.transpose(1,0,2):
        v=predict(method,v,a,weights);path.append(v)
    return np.stack(path,axis=1)

def cem(method,u,target,draws,warm,weights):
    h=len(target);mean=warm[:h].copy();scale=np.full((h,2),.65)
    best=np.zeros((h,2));best_value=np.inf;invalid=0
    for noise in draws:
        a=np.clip(mean+scale*noise[:,:h],-1,1);a[0]=mean;a[1]=best
        paths=rollout(method,u,a,weights);values=cost(paths,a,target)
        bad=~np.isfinite(values)|(np.max(np.abs(paths),axis=(1,2))>cfg['invalid_field_abs'])
        invalid+=int(bad.sum());values[bad]=np.inf
        elite=np.argsort(values)[:cfg['elites']]
        if values[elite[0]]<best_value:
            best=a[elite[0]].copy();best_value=values[elite[0]]
        mean=a[elite].mean(0);scale=np.maximum(.12,a[elite].std(0))
    return best,invalid

def classical(u,target):
    # Mean is conserved by both actuator modes. Linear dynamics are affine at fixed mean.
    h=len(target);actions=np.zeros((1+2*h,h,2))
    actions[1:]=np.eye(2*h).reshape(2*h,h,2)
    paths=rollout('linear',u,actions,{})
    w=np.full(h,dt);w[-1]+=cfg['terminal_weight'];w=np.sqrt(w/n)[:,None]
    M=((paths[1:]-paths[:1])*w).reshape(2*h,-1).T
    b=((target-paths[0])*w).ravel()
    matrix=np.vstack((M,np.eye(2*h)*np.sqrt(dt*cfg['energy_weight'])))
    return lsq_linear(matrix,np.r_[b,np.zeros(2*h)],bounds=(-1,1),tol=1e-9).x.reshape(h,2)
