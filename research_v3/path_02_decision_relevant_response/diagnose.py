import numpy as np,pandas as pd
from common import *
w=np.load(old/'weights.npz')['direct_pair'];rows=[]
for seed in range(820000,820008):
 for hold in [1,3]:
    u,t,_=goal(seed,'burgers',hold);a=bank(seed,0,64,3);a0=a[:8]
    blocks=np.concatenate([a0,a0*[1,0],a0*[0,1],np.zeros_like(a0)])
    b,x,y,z=np.split(rollout(u,blocks,'burgers',hold,'numeric'),4)
    inter=np.sqrt(np.mean((b-x-y+z)**2));response=np.sqrt(np.mean((b-z)**2))
    ref=cost(rollout(u,a,'burgers',hold,'numeric'),a,t[:3],hold)
    for m in ['linear','direct','numeric']:
        pred=cost(rollout(u,a,'burgers',hold,m,927,w),a,t[:3],hold)
        action=a[pred.argmin(),0]
        state=numeric(u[None],action[None],'burgers',hold)[0];ys=[state];acts=[action]
        for j in range(1,6):
            act=classical(state,t[j:j+3],'burgers',hold,1)[0];state=numeric(state[None],act[None],'burgers',hold)[0]
            ys.append(state);acts.append(act)
        rows.append(dict(seed=seed,hold=hold,method=m,true_interaction_rms=inter,true_response_rms=response,first_miss=int(pred.argmin()!=ref.argmin()),J_first_then_mpc=cost(np.array(ys)[None],np.array(acts)[None],t,hold)[0],**rank_stats(pred,ref)))
df=pd.DataFrame(rows);df.to_csv('bottleneck.csv',index=False);print(df.groupby(['method','hold'])[['first_miss','rank','gap','regret','flip','true_interaction_rms']].mean())
