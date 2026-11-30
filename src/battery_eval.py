"""Replay a two-voltage budget on physically recorded, exogenous random pulse steps."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE=Path('data/nasa_rw')
DEST=Path('results/extension')
PRIMARY='tree'
def features(frame,schedule,kind):
    old=frame.old_i.to_numpy()
    new=frame.new_i.to_numpy()
    anchor=frame.anchor_v.to_numpy()
    prev=frame['last_loaded_v' if schedule=='cross' else 'first_rest_v'].to_numpy()
    proxy=(anchor-prev)/np.maximum(old,.25)
    base=np.column_stack((old,new,anchor,frame.rest_start_gap,frame.rest_span,frame.to_origin,
                          frame.temperature,frame.ah_past))
    if kind=='fixed':return base
    return np.column_stack((base,proxy,proxy*new,new*anchor,new*frame.temperature,
                            new*np.log1p(frame.ah_past),old*np.log1p(frame.rest_span)))

def predict(training,testing,schedule,kind):
    x=features(training,schedule,kind)
    # Training objective is measured voltage drop relative to the shared rest anchor.
    y=training.anchor_v-training.y1
    if kind in ('tree','fixed'):
        model=HistGradientBoostingRegressor(max_iter=160,max_leaf_nodes=15,learning_rate=.08,
                   min_samples_leaf=40,early_stopping=False,l2_regularization=.001,random_state=51)
    else:model=make_pipeline(StandardScaler(),Ridge(alpha=10.))
    model.fit(x,y)
    return testing.anchor_v.to_numpy()-model.predict(features(testing,schedule,kind))

def score(training,testing,label):
    # Only defining arrays used by features() cross the deployment boundary.
    keys=['old_i','new_i','anchor_v','last_loaded_v','first_rest_v','temperature','rest_start_gap','rest_span','to_origin','ah_past']
    public=testing[keys]
    records=testing[['group','cell','step','time_origin','time_y','old_i','new_i','y1']].copy()
    for kind,schedule in [('tree','cross'),('tree','locked'),('linear','cross'),('linear','locked'),('fixed','locked')]:
        records[f'{kind}_{schedule}']=predict(training,public,schedule,kind)
    records['persistence']=public.anchor_v
    records['split']=label
    return records

def development(cell):
    d=pd.read_csv(SOURCE/'events_dev.csv.gz')
    return score(d[d.cell!=cell],d[d.cell==cell],'dev')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('split',choices=('dev','room','hot'))
    split=parser.parse_args().split
    train=pd.read_csv(SOURCE/'events_dev.csv.gz')
    if split=='dev':
        with ProcessPoolExecutor(4) as e:df=pd.concat(e.map(development,sorted(train.cell.unique())))
    else:df=score(train,pd.read_csv(SOURCE/f'events_{split}.csv.gz'),split)
    assert np.isfinite(df.select_dtypes('number')).all().all() and (df.time_y>df.time_origin).all()
    df.to_csv(DEST/f'battery_{split}_predictions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    for k in ['tree_cross','tree_locked','linear_cross','linear_locked','fixed_locked','persistence']:
        print(k,(1000*np.sqrt((df[k]-df.y1).square().groupby(df.cell).mean().mean())) if hasattr(df[k],'square') else
              1000*np.sqrt(((df[k]-df.y1)**2).groupby(df.cell).mean().mean()),flush=True)
if __name__=='__main__':main()
