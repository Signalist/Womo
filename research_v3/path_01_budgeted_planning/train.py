import time
import numpy as np
from common import *
w={};costs={};data=np.load(old/'training.npz')
for seed in [927,1631,2749]:
    tic=time.perf_counter();G=np.zeros((23,23));R=np.zeros(23);DG=G.copy();DR=R.copy();N=ND=0
    for s,ca in zip(data['states'],data['actions']):
        u=s[:,:-1].reshape(-1,n);a=ca.reshape(-1,2);y=(s[:,1:].reshape(-1,n)-prior(u,a,'burgers'))/dt
        x=feature(u,a,False,seed);xp=x.reshape(8,6,n,-1)[:,0];yp=y.reshape(8,6,n)[:,0]
        dx=(xp[1:]-xp[0]).reshape(-1,23);dy=(yp[1:]-yp[0]).ravel();DG+=dx.T@dx;DR+=dx.T@dy;ND+=len(dy)
        x=x.reshape(-1,23);G+=x.T@x;R+=x.T@y.ravel();N+=len(x)
    w[str(seed)]=np.linalg.solve(G/N+DG/ND+5e-6*np.eye(23),R/N+DR/ND);costs[str(seed)]=time.perf_counter()-tic
assert np.allclose(w['927'],np.load(old/'weights.npz')['direct_pair'])
np.savez('weights.npz',**w);save('training_cost.json',costs)
