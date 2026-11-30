"""Observation-only GRU. Deployment and fitting never load x, gain, labels, or IDs.
The only output is u. Hidden v has no direct supervision and is not scored."""
from pathlib import Path
import csv
import time
import argparse
import numpy as np
import torch
from torch.nn.functional import pad
from learn import Recurrent
from world import N
def sparse(system,split):
    with np.load(f'data/{system}_{split}.npz') as z:
        y=torch.tensor(z['noisy']);m=torch.tensor(z['mask']);a=torch.tensor(z['a'])
    prev=pad(a,(1,0))
    masks=m.float()
    history=torch.cat((masks*y[:,None],masks,prev[:,None,:,None].expand(-1,2,-1,-1)),dim=-1)[:,:,:-4]
    mtarget=torch.stack((masks[:,:,1:-3],masks[:,:,4:]),3)
    target=torch.stack((y[:,1:-3],y[:,4:]),2)
    return history,a.unfold(1,4,1),mtarget,target
def train(system,seed):
    torch.manual_seed(seed);torch.set_num_threads(1)
    train,val=(sparse(system,s) for s in ('train','val'))
    net=Recurrent(1,'gru')
    opt=torch.optim.AdamW(net.parameters(),lr=.0025)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,100,eta_min=.0002)
    root=Path(f'runs/{system}_sparse_{seed}');root.mkdir(exist_ok=False)
    def loss(data,idx,v):
        h,a,m,y=data
        pred=net(h[idx,v],a[idx]).squeeze(3)
        mask=m[idx,v]
        return ((pred-y[idx]).square()*mask).sum()/mask.sum()
    best=np.inf;t0=time.monotonic()
    with (root/'curve.csv').open('w',buffering=1) as f:
        writer=csv.writer(f);writer.writerow(['epoch','train_mse','val_mse','sec','parameters'])
        for e in range(100):
            hist=[]
            for ix in torch.randperm(len(train[0])).split(64):
                err=loss(train,ix,torch.randint(2,(len(ix),)))
                opt.zero_grad();err.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                hist.append(err.detach())
            scheduler.step()
            with torch.no_grad():
                score=np.mean([loss(val,torch.arange(len(val[0])),v).item() for v in (0,1)])
            writer.writerow([e+1,float(torch.stack(hist).mean()),score,time.monotonic()-t0,sum(p.numel() for p in net.parameters())])
            if score<best:
                best=score;torch.save(net.state_dict(),root/'best.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('system');p.add_argument('seed',type=int)
    args=p.parse_args();train(args.system,args.seed)
