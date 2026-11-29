"""Replay saved actions and witnesses; reconstruct training labels and audit refinement and held-out splits."""
import gzip,hashlib,json
from pathlib import Path
import numpy as np
from common import *
from physics import evolve,rel
folder=Path.cwd();is_one=folder==p1;goals={};checked=0;max_delta=0.;fails=0
files=list(folder.glob('work_*.jsonl'))+list(folder.glob('wall_*.jsonl'))
if is_one:files.append(folder/'proposal_check.jsonl')
for file in files:
    for line in file.open():
        r=json.loads(line);seed=r['seed'];f=r.get('family','burgers');hold=r['hold'];term=r.get('term',1.)
        if (seed,f,hold) not in goals:goals[seed,f,hold]=goal(seed,f,hold)
        u,g,w=goals[seed,f,hold];a=np.array(r['actions'])
        assert a.shape==(6,2) and np.max(abs(a))<=1 and np.max(abs(w))<=1 and np.all(np.count_nonzero(w,axis=-1)==2)
        y=rollout(u,a[None],f,hold,'numeric')[0];out=summarize_episode(y,a,g,hold,term)
        delta=abs(out['J']-r['J']);max_delta=max(max_delta,delta)
        assert delta<1e-10 and out['success']==r['success'] and out['failed']==r['failed'] and np.isclose(out['energy'],r['energy'])
        checked+=1;fails+=int(r['failed'])
        if 'steps' in r:
            for s in r['steps']:
                assert s['ms']>=0 and s['exact']>=0 and s['fallback'] in (0,1)
                if r.get('mode')=='work':assert s['over']==0
grid=[]
for (seed,f,hold),(u,g,w) in goals.items():
    v=initial(stream(seed,1).random(6),128);x=coordinates(128);p=[]
    for a in w:
        v=evolve(v,coef if f=='burgers' else ac,a[0]*np.sin(x)+a[1]*np.cos(2*x),dt*hold,1,64*hold)[-1];p.append(v[::2])
    grid.append(dict(seed=seed,family=f,hold=hold,refined_rel=rel(np.array(p),g)))
import pandas as pd
pd.DataFrame(grid).to_csv('grid_replay.csv',index=False)
training={}
for path in folder.glob('training_*.npz'):
    data=np.load(path);a=data['actions'];s=data['states'];assert np.all(s[:,:,0]==s[:,0:1,0]) and np.max(np.count_nonzero(a,axis=-1))<=1 and not set(data['group'])&{k[0] for k in goals}
    f,hold=path.stem.split('_')[1:];errors=[]
    for states,actions in zip(s,a):
        ys=rollout(states[0,0],actions,f,int(hold),'numeric')
        errors.append(np.max(abs(ys-states[:,1:])))
    assert max(errors)==0;training[path.name]=dict(groups=len(a),runs=len(a)*8,transitions=a.size//2,max_error=max(errors))
save('replay.json',dict(replayed=checked,goals_and_conditions=len(goals),max_objective_delta=max_delta,divergences=fails,training=training,grid_worst=max(x['refined_rel'] for x in grid)))
print(checked,'closed loops reproduced.',max_delta)
