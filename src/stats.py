"""Paired uncertainty with crossed model seeds and physical episodes, not frames."""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from world import SYSTEMS

def interval(arr,ids,reps=3000):
    # seeds x episodes; use the same resampled episode and seed indices for paired differences
    rng=np.random.default_rng(55172)
    seed=rng.integers(arr.shape[0],size=(reps,arr.shape[0]))
    groups=[np.flatnonzero(ids%4==j) for j in range(4)]
    episode=np.concatenate([rng.choice(g,(reps,len(g))) for g in groups if len(g)],axis=1)
    scores=arr[seed[:,:,None],episode[:,None,:]].mean(axis=(1,2))
    return [float(arr.mean()),*np.quantile(scores,[.025,.975]).tolist()]

def summarize():
    rows=[];means=[]; comparisons=[]
    for split in ('test','confirm'):
        tables=glob.glob('runs/'+split+'/*.csv')
        assert len(tables)==38,(split,len(tables))
        df=pd.concat([pd.read_csv(f) for f in tables],ignore_index=True)
        assert len(df)==38*128*4
        for (s,m,h),g in df.groupby(['system','method','h']):
            for metric in ('initial_gain','initial_hold','hidden','post','gain_mae','u','v','variation','hold','revisit'):
                subset=g
                if metric=='post':subset=g[g.regime!='fixed']
                if metric=='variation':subset=g[g.regime=='fixed']
                if metric=='revisit':subset=g[g.regime=='return']
                if subset[metric].isna().all():continue
                t=[subset[subset.layout==v].pivot(index='seed',columns='id',values=metric) for v in ('locked','crossed')]
                ids=t[0].columns.to_numpy()
                d,lo,hi=interval((t[1]-t[0]).to_numpy(),ids)
                rows.append(dict(split=split,system=s,method=m,h=h,metric=metric,locked=t[0].values.mean(),crossed=t[1].values.mean(),delta=d,lo=lo,hi=hi))
        for (s,m,v),g in df[df.h==4].groupby(['system','method','layout']):
            anchor=df[(df.h==4)&(df.system==s)&(df.method=='joint')&(df.layout==v)].set_index('id')
            t=g.pivot(index='seed',columns='id',values='hidden')
            d,lo,hi=interval(t.to_numpy()-anchor.loc[t.columns,'hidden'].to_numpy(),t.columns.to_numpy())
            comparisons.append(dict(split=split,system=s,method=m,layout=v,delta=d,lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv('results/paired.csv',index=False)
    pd.DataFrame(comparisons).to_csv('results/vs_joint.csv',index=False)

def secondary():
    spec=[]
    for family,pattern in [('control','runs/control/*.csv'),('stress','results/stress.csv'),('oracle','results/oracles.csv')]:
        df=pd.concat([pd.read_csv(x) for x in glob.glob(pattern)])
        if family=='control': groups=['system','method'];metrics=['J','energy','mean_ms','timeout']
        if family=='stress': groups=['system','variant'];metrics=['initial_gain','hidden','initial_hold'];df=df[df.h==4]
        if family=='oracle': groups=['system','split','exact_state','exact_gain'];metrics=['mse']
        for key,g in df.groupby(groups):
            for m in metrics:
                t=g.pivot(index='id',columns='layout',values=m)
                d,lo,hi=interval((t.crossed-t.locked).values[None],t.index.to_numpy())
                spec.append(dict(family=family,**dict(zip(groups,key)),metric=m,locked=t.locked.mean(),crossed=t.crossed.mean(),delta=d,lo=lo,hi=hi))
    df=pd.read_csv('results/stress.csv')
    df=df[df.h==4]
    for s,g in df.groupby('system'):
        t=g.pivot(index='id',columns=['variant','layout'],values='initial_gain')
        improvement=lambda v:t[(v,'crossed')]-t[(v,'locked')]
        d,lo,hi=interval((improvement('original')-improvement('shuffled')).values[None],t.index.to_numpy())
        spec.append(dict(family='interaction',system=s,metric='initial_gain',delta=d,lo=lo,hi=hi))
    pd.DataFrame(spec).to_csv('results/secondary.csv',index=False)
if __name__=='__main__':
    summarize()
    secondary()
