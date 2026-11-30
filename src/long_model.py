"""Matched, action-conditioned long-horizon neural predictors. No gain labels in training."""
import argparse
import csv
from pathlib import Path
from time import monotonic
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn

from observer import local_gain, Physics
from branches import spectral_step
from world import N, DT, SYSTEMS, parameters, advance

ROOT=Path('runs/extension/long')
SETS={'train':(120000,4096),'val':(125000,256),'test':(126000,256),'confirm':(127000,256)}

def data_block(system,split,ids):
    n=96 if split=='confirm' else (128 if split=='test' else 64)
    def step(x,a,g):
        if split=='confirm':return spectral_step(x,a,g,system)
        return advance(x,a,g,system,12 if n>64 else 4)
    x,commands,gains,masks,noise,_,_=map(np.stack,zip(*[parameters(int(i),system,n,'fixed') for i in ids]))
    t=np.arange(16)
    # Both endpoint-aligned and ABBA scan orders seen in learning, independent of physics.
    bank=((t+1)//2)%2
    for b,i in enumerate(ids):
        if split=='confirm' or (split in ('train','val') and i%2==0):
            masks[b,1,:16]=masks[b,0,(t//2)%2]
    masks=masks[:,:,:16].copy()
    obs=[]
    for t in range(16):
        obs.append(x[:,0,::n//N]+noise[:,t])
        if t<15:x=step(x,commands[:,t],gains[:,0])
    y=np.stack(obs,axis=1)
    acts=np.column_stack((np.zeros(len(ids)),commands[:,:15]))
    past=np.concatenate((masks*y[:,None],masks,np.broadcast_to(acts[:,None,:,None],(*masks.shape[:3],1))),axis=-1)
    amplitude=np.array([np.random.default_rng([94,int(i)]).uniform(.4,1.) for i in ids])
    queries=np.stack([np.broadcast_to(sign*amplitude[:,None],(len(ids),16))*(np.ones(16) if form==0 else (-1)**np.arange(16))
                      for form in (0,1) for sign in (-1,1)],axis=1)
    future=[]
    for query in queries.transpose(1,0,2):
        field=x.copy()
        for a in query.T:field=step(field,a,gains[:,0])
        future.append(field[...,::n//N])
    # Both encoders have access to the same past measurements and actuator map.
    # Conditional slope projects out a separate offset and trend at every observed site.
    p=Physics(system)
    slope=[]
    for mask in masks.transpose(1,0,2,3):
        est,_=local_gain(y*mask,mask,commands[:,:15],p,order=1,tau=.035)
        slope.append(est-p.prior)
    return dict(past=past.astype('f'),plans=queries.astype('f'),target=np.stack(future,1).astype('f'),
                slope=np.stack(slope,1).astype('f'),hidden=~masks[:,0].any(1),ids=ids)

def build(pair):
    sys,split=pair
    start,n=SETS[split]
    blocks=[data_block(sys,split,ids) for ids in np.array_split(np.arange(start,start+n),n//64)]
    np.savez(f'data/long_{sys}_{split}.npz',**{k:np.concatenate([r[k] for r in blocks]) for k in blocks[0]})

class BranchNet(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.encoder=nn.GRU(2*N+1,96,batch_first=True)
        self.decoder=nn.Sequential(nn.Linear(96+16+1,160),nn.SiLU(),nn.Linear(160,channels*N))
    def forward(self,past,plans,summary):
        _,state=self.encoder(past)
        state=state[0,:,None,:].expand(-1,plans.shape[1],-1)
        scalar=summary[:,None,None].expand(-1,plans.shape[1],-1)
        return self.decoder(torch.cat((state,plans,scalar),-1))

def tensors(system,split):
    with np.load(f'data/long_{system}_{split}.npz') as z:
        return {k:torch.from_numpy(z[k]) for k in z.files}

def scalar(d,idx,bank,kind):
    s=d['slope'][idx,bank]
    return s if kind=='contrast' else torch.zeros_like(s)

def train(job):
    s,kind,seed=job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tr,va=tensors(s,'train'),tensors(s,'val')
    net=BranchNet(1+(s=='reaction'))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    epochs=90
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002)
    dest=ROOT/f'{s}_{kind}_{seed}'
    dest.mkdir(parents=True,exist_ok=False)
    best=np.inf;start=monotonic()
    with (dest/'curve.csv').open('w',buffering=1) as f:
        log=csv.writer(f);log.writerow(['epoch','train','val','wall_s'])
        for epoch in range(epochs):
            losses=[]
            for idx in torch.randperm(len(tr['ids'])).split(128):
                bank=torch.randint(2,(len(idx),))
                pred=net(tr['past'][idx,bank],tr['plans'][idx],scalar(tr,idx,bank,kind))
                loss=(pred-tr['target'][idx].flatten(-2)).square().mean()
                opt.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step();losses.append(float(loss.detach()))
            lr.step()
            with torch.no_grad():
                idx=torch.arange(len(va['ids']))
                score=np.mean([float((net(va['past'][:,b],va['plans'],scalar(va,idx,b,kind))-va['target'].flatten(-2)).square().mean()) for b in (0,1)])
            if score<best:
                best=score;torch.save(net.state_dict(),dest/'best.pt')
            log.writerow([epoch+1,np.mean(losses),score,monotonic()-start])
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('build','train','test_data'))
    args=parser.parse_args()
    if args.phase=='train':
        jobs=[(s,m,i) for i in (11,17,23,37,41) for s in SYSTEMS for m in ('plain','contrast')]
        with ProcessPoolExecutor(8) as pool:list(pool.map(train,jobs))
    else:
        splits=('train','val') if args.phase=='build' else ('test','confirm')
        with ProcessPoolExecutor(4) as pool:list(pool.map(build,[(s,x) for s in SYSTEMS for x in splits]))
