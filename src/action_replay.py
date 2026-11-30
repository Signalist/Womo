"""Replay the published executed actions without loading a planner, estimator or estimated gain."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from branches import spectral_step
from world import DT,N,advance,forcing,grid,parameters

ROOT=Path('results/extension')
def verify(group):
    split,s,df=group
    n=128 if split=='test' else 96
    count=int(df.candidates.iloc[0]) if 'candidates' in df else 17
    def plant(x,a,g):
        if n==96:return spectral_step(x,a,g,s)
        return advance(x,a,g,s,12)
    maxima=[];total=0
    # Regenerate each physical prefix once, including the actual actions.
    for ids in np.array_split(np.sort(df.id.unique()),max(1,df.id.nunique()//64)):
        x,a,g,_,_,_,_=map(np.stack,zip(*[parameters(int(i),s,n,'fixed') for i in ids]))
        for k in range(15):x=plant(x,a[:,k],g[:,0])
        target=np.zeros_like(x[...,::n//N])
        signs=np.array([np.random.default_rng([613,int(i)]).choice([-1.,1.]) for i in ids])
        target[:,0]=.55*signs[:,None]*forcing(grid(N))
        for (layout,K),sub in df[df.id.isin(ids)].groupby(['layout','interval']):
            sub=sub.set_index('id').loc[ids]
            commands=np.stack(sub.actions.map(json.loads))
            assert np.max(abs(commands))<=1 and np.all(np.isin(commands,np.linspace(-1.,1.,count)))
            assert np.all(np.diff(commands,axis=1)[:,np.arange(1,16)%K!=0]==0)
            current=x.copy()
            integral=np.zeros(len(ids))
            for k,u in enumerate(commands.T):
                current=plant(current,u,g[:,0])
                mse=np.mean((current[...,::n//N]-target)**2,axis=(1,2))
                integral+=DT*(mse+.012*u**2)
            diff=max(np.max(abs(sub.J-(integral+mse))),np.max(abs(sub.energy-DT*np.sum(commands**2,axis=1))))
            maxima.append(float(diff));total+=len(sub)
    assert max(maxima)<1e-10
    return dict(system=s,split=split,rollouts=total,worst_abs_diff=max(maxima))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--grid",action="store_true")
    grid_mode=parser.parse_args().grid
    tasks=[]
    if grid_mode:
        rows=pd.read_csv(ROOT/"action_grid.csv")
        for (s,count),g in rows.groupby(["system","candidates"]):
            tasks.append((f"grid_{count}",s,g))
        name="action_grid_replay.json"
    else:
        for split in ("test","confirm"):
            df=pd.read_csv(ROOT/f"feedback_{split}.csv")
            tasks.extend((split,s,g) for s,g in df.groupby("system"))
        name="action_replay.json"
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(verify,tasks))
    (ROOT/name).write_text(json.dumps(rows,indent=2))
