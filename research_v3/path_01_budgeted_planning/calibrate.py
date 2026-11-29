import json,time
import numpy as np
from common import *
weights=np.load('weights.npz');out={};pool=[]
for hold in (1,3):
    latency={}
    for m in ('linear','cheap','exact','mpc'):
        ts=[]
        for seed in range(811000,811004):
            u,t,_=goal(seed,'burgers',hold);a=bank(seed,0,32,3)
            for j in range(3):
                tic=time.perf_counter()
                if m=='mpc':res=classical(u,t[:3],'burgers',hold,1)
                else:res=cost(rollout(u,a,'burgers',hold,{'linear':'linear','cheap':'direct','exact':'numeric'}[m],927,weights['927']),a,t[:3],hold)
                if j:ts.append(time.perf_counter()-tic)
        latency[m]=float(np.median(ts))/(1 if m=='mpc' else 32)
    cal={}
    for fs in (927,1631,2749):
        data=[]
        for seed in range(811000,811006):
            u,t,_=goal(seed,'burgers',hold);a=bank(seed,0,64,3)
            costs=[cost(rollout(u,a,'burgers',hold,m,fs,weights[str(fs)]),a,t[:3],hold) for m in ('direct','linear','numeric')]
            v,l,r=costs;data.extend(zip(v,l-v,r-v))
        data=np.array(data);X=np.column_stack([np.ones(len(data)),data[:,:2]])
        beta=np.linalg.lstsq(X,data[:,2],rcond=None)[0];cal[str(fs)]=beta.tolist()
    tiers=[(latency['cheap']+latency['linear'])*N+latency['exact']*K for N,K in [(24,3),(64,8)]]
    out[str(hold)]=dict(per_candidate_seconds=latency,beta=cal,unit_budgets=tiers,soft_seconds=[max(.002,1.55*v+.0006) for v in tiers])
save('calibration.json',out);print(out)
