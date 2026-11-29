"""Direct scalar MSE head. Each row summarizes one future goal and action prefix; no learned state transition."""
import numpy as np
from common import basis,dt
def value_features(u,a,target,hold,seed):
    h=a.shape[1];t=dt*hold*h
    disp=dt*hold*(a.sum(1)@basis);v=u+disp-target
    mse=np.mean(v*v,axis=1)
    dx=2*np.pi/len(u);ux=(np.roll(u,-1)-np.roll(u,1))/(2*dx)
    lap=(np.roll(u,-1)+np.roll(u,1)-2*u)/dx**2
    scaled=np.broadcast_to(u,(len(a),len(u)))
    fields=[scaled,np.broadcast_to(ux,scaled.shape),np.broadcast_to(lap,scaled.shape),np.broadcast_to(u*ux,scaled.shape),scaled**3,disp,disp*ux,disp*scaled]
    base=np.stack([np.mean(v*f,axis=1) for f in fields],axis=1)
    moments=np.column_stack([np.ones(len(a)),mse,np.mean(disp**2,axis=1),np.mean(u*u)*np.ones(len(a)),np.mean(u**4)*np.ones(len(a)),*a.mean(1).T])
    # Quadratic time scaling separates first and second order error in the ballistic approximation.
    return np.column_stack([base*t,base*t*t,moments*t*t]),mse
def values(u,a,target,hold,terminal,w,seed):
    costs=[]
    for j,g in enumerate(target):
        x,b=value_features(u,a[:,:j+1],g,hold,seed);costs.append(np.maximum(0,b+x@w))
    mse=np.array(costs).T
    return dt*hold*(mse.sum(1)+.002*(a*a).sum((1,2)))+terminal*mse[:,-1]
