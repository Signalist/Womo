"""Development bottleneck curves use inherited weights before fitting any new models."""
import time
import numpy as np,pandas as pd
from common import *
w=np.load(old/'weights.npz')['direct_pair'];rows=[];cold={}
u,tgt,_=goal(810000,'burgers',1);a=bank(810000,0,32,3)
for method in ('linear','direct','numeric','mpc'):
    tic=time.perf_counter()
    if method=='mpc':classical(u,tgt[:3],'burgers',1,1)
    else:rollout(u,a,'burgers',1,method,927,w)
    cold[method]=time.perf_counter()-tic
for seed in range(810000,810004):
 for hold in [1,3]:
    u,tar,_=goal(seed,'burgers',hold)
    for method in ('linear','direct','numeric','mpc'):
     for h in [1,3]:
      for count in ([16,64] if method!='mpc' else [0]):
        state=u.copy();ys=[];acts=[];elapsed=err=evals=0
        for j in range(6):
            target=tar[j:j+h];tic=time.perf_counter()
            if method=='mpc':plan=classical(state,target,'burgers',hold,1)
            else:
                a=bank(seed,j,count,len(target));y=rollout(state,a,'burgers',hold,method,927,w)
                plan=a[np.argmin(cost(y,a,target,hold))]
            elapsed+=time.perf_counter()-tic
            if method!='mpc':
                ref=rollout(state,a[:4],'burgers',hold,'numeric');err+=np.linalg.norm(y[:4]-ref)/np.linalg.norm(ref);evals+=1
            state=numeric(state[None],plan[:1],'burgers',hold)[0];ys.append(state);acts.append(plan[0])
        rows.append(dict(seed=seed,hold=hold,horizon=h,method=method,N=count,plan_ms=elapsed*1000/6,field=err/max(evals,1) if evals else None,**summarize_episode(np.array(ys),np.array(acts),tar,hold,1)))
df=pd.DataFrame(rows);df.to_csv('bottleneck.csv',index=False);save('cold_first_dispatch.json',cold)
import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,2,figsize=(9,6))
sub=df[df.hold==1].groupby(['method','N','horizon'],as_index=False).mean(numeric_only=True)
for method,d in sub.groupby('method'):
    fixed=d[d.horizon==3].sort_values('N');wide=d[d.N==d.N.max()].sort_values('horizon')
    if method!='mpc':
        ax[0,0].scatter(fixed.plan_ms,fixed.field*100,label=method);ax[0,1].plot(fixed.N,fixed.J,'o-',label=method)
    ax[1,0].plot(wide.horizon,wide.J,'o-',label=method);ax[1,1].scatter(d.plan_ms,d.J,label=method)
for a,x,y in zip(ax.flat,['ms / decision','Candidates','Horizon','ms / decision'],['Field error (%)','Closed-loop J','Closed-loop J','Closed-loop J']):
    a.set(xlabel=x,ylabel=y);a.legend(fontsize=7);a.grid(alpha=.2)
fig.tight_layout();fig.savefig('bottleneck.png',dpi=125)
print(df.groupby(['method','hold'])[['J','plan_ms']].mean())
