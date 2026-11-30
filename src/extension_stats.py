"""All contrasts pair the physical episode or physical cell. No frame-level inference."""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('results/extension')
def paired(x,seed=6771,groups=None,denom=None):
    x=np.asarray(x,float)
    if groups is None:groups=np.zeros(len(x),int)
    rng=np.random.default_rng(seed)
    ix=np.concatenate([rng.choice(idx,(6000,len(idx))) for g in np.unique(groups) if len(idx:=np.flatnonzero(groups==g))],axis=1)
    means=x[ix].mean(1)
    d=x.mean()
    if denom is not None:
        denom=np.asarray(denom)
        means=100*means/denom[ix].mean(1)
        d=100*d/denom.mean()
    lo,hi=np.quantile(means,[.025,.975])
    return dict(estimate=d,lo=lo,hi=hi)

def feedback():
    rows=[]
    for split in ('test','confirm','mechanism'):
        df=pd.read_csv(ROOT/f'feedback_{split}.csv')
        if 'updates' not in df:df['updates']='joint'
        for (s,u),g in df.groupby(['system','updates']):
            assert not g.duplicated(['id','interval','layout']).any()
            assert (g[g.timeouts==0].groupby(['id','layout'])['first'].nunique()==1).all()
            t=g.pivot(index='id',columns=['layout','interval'],values='J')
            dif=t['crossed']-t['locked']
            for k in dif.columns:
                rows.append(dict(system=s,split=split,updates=u,metric='cost',interval=k,locked=t['locked',k].mean(),crossed=t['crossed',k].mean(),**paired(dif[k])))
                rows.append(dict(system=s,split=split,updates=u,metric='cost_pct',interval=k,**paired(dif[k],denom=t['locked',k])))
                if k!=1:rows.append(dict(system=s,split=split,updates=u,metric='interaction_vs1',interval=k,**paired(dif[k]-dif[1])))
            for metric in ('energy','terminal','mean_ms','peak_ms'):
                m=g.pivot(index='id',columns=['layout','interval'],values=metric)
                for k in dif.columns:
                    rows.append(dict(system=s,split=split,updates=u,metric=metric,interval=k,locked=m['locked',k].mean(),crossed=m['crossed',k].mean(),**paired(m['crossed',k]-m['locked',k])))
    pd.DataFrame(rows).to_csv(ROOT/'feedback_summary.csv',index=False)

def battery():
    cells=[]; summary=[]
    offsets=pd.read_csv(ROOT/"battery_offsets.csv.gz")
    for split in ('dev','room','hot'):
        df=pd.read_csv(ROOT/f'battery_{split}_predictions.csv.gz')
        src=offsets[offsets.split==split][['cell','step','rest_start_gap']]
        df=df.merge(src,on=['cell','step'],validate='one_to_one')
        if split!='dev':
            history=pd.read_csv(ROOT/f'battery_{split}_history.csv.gz')
            keys=['group','cell','step','time_origin','time_y','new_i','y1']
            df=df.merge(history,on=keys,validate='one_to_one')
        models=['tree_locked','tree_cross','linear_locked','linear_cross','fixed_locked','persistence']
        if split!='dev':models+=['period0','period1','period8']
        for subset,block in [('all',df),('low',df[df.new_i<=1.55]),('high',df[df.new_i>=2.95]),
                             ('near',df[df.rest_start_gap<=.10])]:
            for (g,cell),r in block.groupby(['group','cell']):
                for model in models:
                    sq=(1000*(r[model]-r.y1))**2
                    cells.append(dict(split=split,group=g,cell=cell,subset=subset,method=model,
                                n=len(r),mse_mV2=sq.mean(),scaled_mse=(sq/r.new_i**2).mean()))
    table=pd.DataFrame(cells)
    for split,block in table.groupby('split'):
        pairs=[('tree_cross','tree_locked'),('linear_cross','linear_locked'),('tree_cross','fixed_locked')]
        if split!='dev':pairs += [('period1','period0'),('period8','period0'),('period8','period1')]
        for a,b in pairs:
            for metric in ('mse_mV2','scaled_mse'):
                t=block.pivot(index=['group','cell'],columns=['method','subset'],values=metric)
                dif=t[a]-t[b]
                for sub in list(dif.columns)+['high_minus_low']:
                    if sub=='high_minus_low':d=dif.high-dif.low;ra=rb=np.nan
                    else:
                        d=dif[sub];ra=np.sqrt(t[a,sub].mean());rb=np.sqrt(t[b,sub].mean())
                    d=d.dropna()
                    if d.empty:continue
                    sf=np.array(list(itertools.product((-1,1),repeat=len(d))))
                    p=np.mean((sf@d.to_numpy()/len(d))<=d.mean()+1e-12)
                    summary.append(dict(split=split,method=a,reference=b,metric=metric,subset=sub,ncell=len(d),
                               improved=int((d<0).sum()),rmse=ra,reference_rmse=rb,one_sided_signflip=p,
                               **paired(d,groups=d.index.get_level_values(0).to_numpy())))
    table.to_csv(ROOT/'battery_cells.csv',index=False)
    pd.DataFrame(summary).to_csv(ROOT/'battery_summary.csv',index=False)

def neural():
    d=pd.read_csv(ROOT/'long.csv.gz')
    rows=[]
    for (split,s),g in d.groupby(['split','system']):
        def matrix(method,layout,command):
            q=g[(g.method==method)&(g.layout==layout)&(g.command==command)]
            return q.pivot(index='seed',columns='id',values='mse').sort_index().to_numpy()
        def push(m,key,val):
            rng=np.random.default_rng(588)
            ss=rng.integers(val.shape[0],size=(6000,val.shape[0]))
            ep=rng.integers(val.shape[1],size=(6000,val.shape[1]))
            boot=val[ss[:,:,None],ep[:,None,:]].mean((1,2))
            lo,hi=np.quantile(boot,[.025,.975])
            rows.append(dict(split=split,system=s,method=m,metric=key,estimate=val.mean(),lo=lo,hi=hi))
        for m in sorted(g.method.unique()):
            for q in ('alternate','sustain'):
                for l in ('locked','crossed'):push(m,q+'_'+l,matrix(m,l,q))
            def delta(q):return matrix(m,'crossed',q)-matrix(m,'locked',q)
            push(m,'interaction',delta('sustain')-delta('alternate'))
            push(m,'sustain_delta',delta('sustain'))
        for b in ('plain','joint','shuffled_slope'):
            push('contrast','sustain_crossed_minus_'+b,matrix('contrast','crossed','sustain')-matrix(b,'crossed','sustain'))
    pd.DataFrame(rows).to_csv(ROOT/'long_summary.csv',index=False)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('analysis',choices=('neural','feedback','battery','all'))
    selected=parser.parse_args().analysis
    for fn in (feedback,neural,battery):
        if selected in ('all',fn.__name__):fn()
