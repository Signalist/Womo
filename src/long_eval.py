from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from long_model import ROOT,BranchNet,tensors
from observer import Physics,Filter
from world import N,SYSTEMS
from concurrent.futures import ProcessPoolExecutor

def score(d,pred,layout,method,seed):
    target=d['target'].numpy()
    err=(pred.reshape(target.shape)-target)**2
    hidden=d['hidden'].numpy()
    mse=(err[:,:,0]*hidden[:,None]).sum(-1)/hidden.sum(1)[:,None]
    if err.shape[2]==2:mse=(mse+err[:,:,1].mean(-1))*.5
    result=[]
    for k,key in enumerate(('sustain','alternate')):
        vals=mse[:,2*k:2*k+2].mean(1)
        result.extend(dict(id=int(i),layout=('locked','crossed')[layout],command=key,method=method,seed=seed,mse=float(v)) for i,v in zip(d['ids'],vals))
    return result

def evaluate(key):
    system,split=key
    torch.set_num_threads(1)
    d=tensors(system,split)
    past=d['past'];rows=[]
    cfg=json.load(open('configs/selected.json'))[system]['joint'];p=Physics(system)
    for layout in (0,1):
        hist=past[:,layout]
        obs=hist.numpy()
        f=Filter(p,len(obs),'joint',**cfg)
        for t in range(16):
            f.update(obs[:,t,:N],obs[:,t,N:2*N].astype(bool),obs[:,t,-1] if t else None)
        pred=[]
        for q in d['plans'].numpy().transpose(1,0,2):
            x=f.x.copy()
            for a in q.T:x=p.step(x,a)
            pred.append(x[:,:-1])
        rows+=score(d,np.stack(pred,1),layout,'joint',0)
        for kind in ('plain','contrast'):
            for seed in (11,17,23,37,41):
                net=BranchNet(1+(system=='reaction'))
                net.load_state_dict(torch.load(ROOT/f'{system}_{kind}_{seed}'/'best.pt',weights_only=True))
                net.eval()
                slope=d['slope'][:,layout]
                with torch.no_grad():
                    pred=net(hist,d['plans'],slope if kind=='contrast' else torch.zeros_like(slope))
                    rows+=score(d,pred.numpy(),layout,kind,seed)
                    if kind=='contrast':
                        perm=np.random.default_rng(8173).permutation(len(slope))
                        pred=net(hist,d['plans'],slope[perm])
                        rows+=score(d,pred.numpy(),layout,'shuffled_slope',seed)
    return pd.DataFrame(rows).assign(system=system,split=split)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        tables=list(pool.map(evaluate,[(s,g) for s in SYSTEMS for g in ('test','confirm')]))
    pd.concat(tables).to_csv('results/extension/long.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
