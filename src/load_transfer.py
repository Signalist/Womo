"""Sign-consistent physical readout fitted on discharge only and transferred to charging."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from battery_eval import SOURCE,DEST

def design(d,mode):
    old=d.old_i.to_numpy()
    new=d.new_i.to_numpy()
    anchor=d.anchor_v.to_numpy()
    if mode=='fixed':return np.column_stack((old,-new))
    earlier=d.last_loaded_v if mode=='cross' else d.first_rest_v
    diff=anchor-earlier.to_numpy()
    return np.column_stack((diff,-new,-new*diff/old))

def main():
    train=pd.read_csv(SOURCE/'events_dev.csv.gz')
    train=train[abs(train.old_i)>=.25].copy()
    freq=train.groupby('cell').cell.transform('size').to_numpy()
    w=1/np.sqrt(freq)
    responses=(train.y1-train.anchor_v).to_numpy()
    coefficients={}
    for name in ('fixed','locked','cross'):
        # Each training cell gets equal weight; no held-out voltage labels used.
        Z=design(train,name)
        coefficients[name]=np.linalg.lstsq(Z*w[:,None],responses*w,rcond=None)[0]
    (DEST/'load_coefficients.json').write_text(json.dumps({k:v.tolist() for k,v in coefficients.items()},indent=2))
    pieces=[]
    for split in ('room','hot','signed'):
        d=pd.read_csv(SOURCE/f'events_{split}.csv.gz')
        d=d[(abs(d.old_i)>=.25)&(abs(d.new_i)>=.25)].copy()
        public=d[['anchor_v','old_i','new_i','last_loaded_v','first_rest_v']]
        out=d[['cell','step','old_i','new_i','anchor_v','y1']].copy()
        out['split']=split
        for mode,w in coefficients.items():out[mode]=public.anchor_v+design(public,mode)@w
        out['unfitted']=public.anchor_v-public.new_i*(public.anchor_v-public.last_loaded_v)/public.old_i
        pieces.append(out)
    predictions=pd.concat(pieces)
    predictions.to_csv(DEST/'load_predictions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    cells=[]
    for (split,cell),g in predictions.groupby(['split','cell']):
        masks={'all':np.ones(len(g),bool),'discharge':g.new_i>0,'charge':g.new_i<0,'reversal':g.new_i*g.old_i<0}
        for key,m in masks.items():
            subset=g[m]
            if subset.empty:continue
            for model in ('cross','locked','fixed','unfitted'):
                cells.append(dict(split=split,cell=cell,subset=key,model=model,n=len(subset),
                                  mse_mV2=np.mean((1000*(subset[model]-subset.y1))**2)))
    pd.DataFrame(cells).to_csv(DEST/'load_cells.csv',index=False)
if __name__=='__main__':main()
