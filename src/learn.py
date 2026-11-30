"""Mask-aware recurrent field predictors. Training splits only, multi-horizon loss."""
import argparse
from pathlib import Path
import csv
import time
import numpy as np
import torch
from torch import nn
from world import N, STEPS

class Recurrent(nn.Module):
    def __init__(self, channels, kind):
        super().__init__()
        self.kind = kind
        # The context variant aggregates a causal window of precision-weighted Gaussian
        # evidence (HiP-RSSM encoder principle). Both use a nonlinear GRU state filter.
        width = 88 if kind=='gru' else 81
        context = 0 if kind=='gru' else 4
        feat = 2*N+1
        if context:
            self.context = nn.Sequential(nn.Linear(feat,32),nn.SiLU(),nn.Linear(32,2*context))
        self.rnn = nn.GRU(feat+context,width,batch_first=True)
        self.head = nn.Sequential(nn.Linear(width+context+4,96),nn.SiLU(),nn.Linear(96,2*channels*N))
        self.channels=channels
    def forward(self, history, plans):
        if self.kind != 'gru':
            value, raw = self.context(history).chunk(2,-1)
            weight = torch.nn.functional.softplus(raw)
            def recent(v):
                total=v.cumsum(1)
                return total-torch.nn.functional.pad(total[:,:-12],(0,0,12,0))[:,:total.shape[1]]
            context = recent(value*weight)/(1+recent(weight))
            history=torch.cat([history,context],-1)
        state,_=self.rnn(history)
        if self.kind!='gru':
            state=torch.cat([state,context],-1)
        # One-step head sees only the first action. The four-step head receives four.
        one_plan = torch.cat((plans[:,:,:1],torch.zeros_like(plans[:,:,1:])),dim=-1)
        d=self.channels*N
        one=self.head(torch.cat((state,one_plan),-1))[...,:d]
        four=self.head(torch.cat((state,plans),-1))[...,d:]
        return torch.stack([one,four],2).reshape(*one.shape[:2],2,self.channels,N)

def tensors(system,split):
    with np.load(f'data/{system}_{split}.npz') as z:
        x=torch.tensor(z['x'])
        a=torch.tensor(z['a'])
        mask=torch.tensor(z['mask'])
        obs=torch.tensor(z['noisy'])
    prev=nn.functional.pad(a,(1,0))
    features=[]
    for m in mask.unbind(1):
        features.append(torch.cat([obs*m,m.float(),prev.unsqueeze(-1)],-1)[:,:-4])
    plans=a.unfold(1,4,1)
    targets=torch.stack([x[:,1:-3],x[:,4:]],2)
    return torch.stack(features,1),plans,targets

def train(system,kind,seed,epochs):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tr,va=(tensors(system,s) for s in ('train','val'))
    from hip import HiddenParameterFilter
    net=HiddenParameterFilter(tr[2].shape[-2]) if kind=="hip" else Recurrent(tr[2].shape[-2],kind)
    count=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=.0025)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002)
    root=Path(f'runs/{system}_{kind}_{seed}')
    root.mkdir(exist_ok=False)
    best=np.inf
    tick=time.monotonic()
    with (root/'curve.csv').open('w',buffering=1) as f:
        log=csv.writer(f)
        log.writerow(['epoch','train_mse','val_mse','sec','parameters'])
        for epoch in range(epochs):
            net.train()
            losses=[]
            for idx in torch.randperm(len(tr[0])).split(64):
                bank=torch.randint(2,(len(idx),))
                pred=net(tr[0][idx,bank],tr[1][idx])
                loss=(pred-tr[2][idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                losses.append(loss.detach())
            lr.step()
            net.eval()
            with torch.no_grad():
                vl=torch.stack([(net(va[0][:,b],va[1])-va[2]).square().mean() for b in (0,1)]).mean().item()
            log.writerow([epoch+1,float(torch.stack(losses).mean()),vl,time.monotonic()-tick,count])
            if vl < best:
                best=vl
                torch.save(net.state_dict(),root/'best.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('system')
    p.add_argument('kind',choices=('gru','context','hip'))
    p.add_argument('seed',type=int)
    p.add_argument('--epochs',type=int,default=100)
    args=p.parse_args()
    train(args.system,args.kind,args.seed,args.epochs)
