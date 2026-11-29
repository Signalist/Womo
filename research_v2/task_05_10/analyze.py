import json
from pathlib import Path
import numpy as np
import pandas as pd
from control_env import basis,cfg,coef,cost,dt,episode,n,stream,truth_path
from physics import coordinates,evolve,initial,rel
from stats import interval
def save(d,p):d.to_csv(p,index=False,float_format='%.10g')
m=pd.read_json('outputs/test/metrics.jsonl',lines=True);t=pd.read_json('timed.jsonl',lines=True)
assert len(m)==24*9 and len(t)==24*6
assert not m.duplicated(['seed','method']).any() and set(m.seed)==set(range(731000,731024))
train=np.load('training.npz');a=train['actions'];s=train['states']
assert a.shape==(128,8,6,2) and s.shape==(128,8,7,64) and np.all(s[:,:,0]==s[:,0:1,0])
assert np.all(np.count_nonzero(a,axis=-1)<=1) and np.max(abs(a))<=1 and np.all(a[:,0]==0)
assert set(train['group_ids']).isdisjoint(set(m.seed))
tests=[];grids=[]
for seed,b in m.groupby('seed'):
    archive=np.load(Path('outputs/test')/f'{seed}.npz');u=archive['u0'];target=archive['target'];w=archive['witness']
    assert np.all(abs(w)<=1) and np.all(np.count_nonzero(w,axis=-1)==2)
    assert np.array_equal(truth_path(u,w[None])[0],target)
    for _,r in b.iterrows():
        actions=archive[r.method+'_actions'];p=truth_path(u,actions[None])
        assert np.all(abs(actions)<=1) and np.array_equal(p[0],archive[r.method+'_path'])
        assert np.isclose(cost(p,actions[None],target)[0],r.objective)
        assert r.model_transitions==(97 if r.method=='linear_mpc' else 960)
        assert r.planner_updates==6
    for _,r in t[t.seed==seed].iterrows():
        ac=np.array(r.actions);assert np.isclose(cost(truth_path(u,ac[None]),ac[None],target)[0],r.objective)
    zero=np.zeros_like(w)
    tests.append(dict(seed=seed,witness_cost=cost(target[None],w[None],target)[0],zero_cost=cost(truth_path(u,zero[None]),zero[None],target)[0]))
    d=stream(seed,1).random(6)
    for size,sub in ((64,32),(128,64)):
        x=coordinates(size);v=initial(d,size);p=[]
        for amp in w:
            v=evolve(v,coef,amp[0]*np.sin(x)+amp[1]*np.cos(2*x),dt,1,sub)[-1];p.append(v[::size//64])
        grids.append(dict(seed=seed,n=size,substeps=sub,trajectory_rel=rel(np.array(p),target)))
save(pd.DataFrame(grids),'grid_check.csv');save(pd.DataFrame(tests),'reachability.csv')
metrics=['field','zero','response','interaction','interaction_abs','interaction_true_rms','first_interaction','action_response_rms','rank','regret','elite_regret','objective','terminal','tracking','energy','success','failed','invalid_candidates','planning_s','plant_s','model_transitions']
save(m.groupby('method')[metrics].mean().reset_index(),'means.csv')
pairs=[]
for col in metrics:
    p=m.pivot(index='seed',columns='method',values=col).astype(float)
    for cand,other in [('structured_pair',o) for o in p.columns if o!='structured_pair']+[('direct_pair','direct'),('structured','direct'),('linear_mpc','numerical'),('structured','direct_pair')]:
        pairs.append(dict(metric=col,candidate=cand,other=other,**interval(p[cand]-p[other])))
    pairs.append(dict(metric=col,candidate='difference_in_differences',other='(structured_pair-structured)-(direct_pair-direct)',**interval((p.structured_pair-p.structured)-(p.direct_pair-p.direct))))
save(pd.DataFrame(pairs),'paired.csv')
timed=[]
for method,b in t.groupby('method'):
    lat=np.concatenate(b.latencies.values);timed.append(dict(method=method,objective=b.objective.mean(),success=b.success.mean(),failed=b.failed.sum(),invalid=b.invalid_candidates.sum(),calls=b.model_transitions.mean(),mean_ms=lat.mean()*1000,p95_ms=np.percentile(lat,95)*1000,max_ms=max(lat)*1000,over_soft=int((lat>cfg['time_slice_s']).sum())))
save(pd.DataFrame(timed),'timed_summary.csv')
pt=t.pivot(index='seed',columns='method',values='objective')
save(pd.DataFrame([dict(other=o,**interval(pt.structured_pair-pt[o])) for o in pt if o!='structured_pair']),'timed_paired.csv')
print('Verified control episode replay, reachability, held action family, splits and all measured costs.',len(m),len(t))
