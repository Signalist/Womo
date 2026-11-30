"""History-aware reference. Covariates contain every permitted past voltage, no scored labels."""
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from battery_eval import SOURCE,DEST

def history(frame,period):
    blocks=[]
    for _,rows in frame.groupby('cell',sort=False):
        rows=rows.sort_values('time_origin')
        old=rows.old_i.to_numpy()
        used=(np.arange(len(rows))%period==0 if period else np.zeros(len(rows),bool))
        v=np.where(used,rows.last_loaded_v,rows.first_rest_v)
        proxy=(rows.anchor_v.to_numpy()-v)/np.maximum(.25,old)
        a=pd.Series(np.where(used,proxy,np.nan))
        prev=a.ffill().fillna(0).to_numpy()
        age=np.arange(len(rows))-np.maximum.accumulate(np.where(used,np.arange(len(rows)),-1))
        x=pd.DataFrame(dict(old=old,new=rows.new_i.to_numpy(),anchor=rows.anchor_v.to_numpy(),proxy=proxy,
                    span=rows.rest_span.to_numpy(),gap=rows.rest_start_gap.to_numpy(),origin=rows.to_origin.to_numpy(),
                    temperature=rows.temperature.to_numpy(),ah=rows.ah_past.to_numpy(),
                    last_contrast=prev,contrast_age=np.minimum(age,64),used=used.astype(float)))
        x['effect']=x['new']*x.proxy
        x['memory_effect']=x['new']*prev
        for span in (4,16,64):
            for col in ('proxy','anchor','temperature','old'):
                x[f'{col}_{span}']=x[col].ewm(span=span,adjust=False).mean()
        x.index=rows.index
        blocks.append(x)
    return pd.concat(blocks).sort_index().to_numpy()

def evaluate(split):
    tr=pd.read_csv(SOURCE/'events_dev.csv.gz')
    te=pd.read_csv(SOURCE/f'events_{split}.csv.gz')
    public=['cell','time_origin','old_i','new_i','anchor_v','last_loaded_v','first_rest_v','temperature','rest_start_gap','rest_span','to_origin','ah_past']
    out=te[['group','cell','step','new_i','time_origin','time_y','y1']].copy()
    for p in (0,1,8):
        model=HistGradientBoostingRegressor(max_iter=160,max_leaf_nodes=15,learning_rate=.08,min_samples_leaf=40,
                    early_stopping=False,l2_regularization=.001,random_state=51)
        model.fit(history(tr[public],p),tr.anchor_v-tr.y1)
        out[f'period{p}']=te.anchor_v-model.predict(history(te[public],p))
    out.to_csv(DEST/f'battery_{split}_history.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=('room','hot'))
    evaluate(p.parse_args().split)
