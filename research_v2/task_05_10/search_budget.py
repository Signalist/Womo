"""Post hoc search sensitivity on fresh goals. Average four CEM seeds within each episode."""
from concurrent.futures import ProcessPoolExecutor
import csv
import time
import numpy as np
import pandas as pd
from control_env import cfg,cost,episode,numeric,stream
from planning import cem
from stats import interval

def experiment(seed):
    weights=dict(np.load('weights.npz'));u,target,_=episode(seed);h=cfg['horizon'];rows=[]
    for repeat in range(4):
        draws=stream(seed,81+repeat).normal(size=(6,2,128,h,2))
        for pop in (32,128):
            for m in ['direct_pair','structured_pair','numerical']:
                st=u.copy();warm=np.zeros((h,2));path=[];ac=[];invalid=0;t=0.
                for j in range(6):
                    tic=time.perf_counter();plan,bad=cem(m,st,target[j:j+h],draws[j,:,:pop],warm,weights);t+=time.perf_counter()-tic
                    warm.fill(0);warm[:len(plan)-1]=plan[1:];invalid+=bad
                    st=numeric(st[None],plan[:1])[0];path.append(st);ac.append(plan[0])
                path=np.array(path);ac=np.array(ac);err=np.mean((path-target)**2,axis=-1)
                fail=not np.isfinite(path).all() or np.max(abs(path))>cfg['invalid_field_abs']
                rows.append(dict(seed=seed,repeat=repeat,population=pop,method=m,objective=cfg['failed_cost'] if fail else cost(path[None],ac[None],target)[0],
                                 failed=fail,invalid=invalid,success=not fail and np.sqrt(err[-1])<=cfg['terminal_rms_success'] and err.mean()<=cfg['mean_tracking_mse_success'],
                                 numeric_actions=ac.tolist(),planning_s=t,model_transitions=2*pop*15))
    return rows

if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        df=pd.DataFrame(sum(ex.map(experiment,range(751000,751016)),[]))
    df.to_csv('search_budget.csv',index=False)
    p=df.groupby(['seed','population','method']).objective.mean().unstack()
    res=[]
    for n,g in p.groupby(level='population'):
        res.append(dict(population=n,comparison='structured_pair-direct_pair',**interval(g.structured_pair-g.direct_pair)))
    for m in p:
        v=p[m].unstack();res.append(dict(population='128-32',comparison=m,**interval(v[128]-v[32])))
    pd.DataFrame(res).to_csv('search_paired.csv',index=False)
    print(df.groupby(['method','population'])[['objective','success','planning_s']].mean())
