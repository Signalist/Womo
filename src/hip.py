"""Clean-room sparse-field HiP-RSSM adapter: Gaussian task posterior and structured
Gaussian state. Each state block has one observable and one memory coordinate."""
import torch
from torch import nn
from torch.nn.functional import softplus, pad
from world import N

class HiddenParameterFilter(nn.Module):
    def __init__(self,channels,width=48):
        super().__init__()
        self.channels=channels
        self.width=width
        self.obs=nn.Sequential(nn.Linear(2*N,96),nn.SiLU(),nn.Linear(96,2*width))
        self.task=nn.Sequential(nn.Linear(4*N+1,48),nn.SiLU(),nn.Linear(48,8))
        self.motion=nn.Parameter(torch.zeros(4,width))
        with torch.no_grad():self.motion[1].fill_(.5)
        self.control=nn.Sequential(nn.Linear(1,40),nn.SiLU(),nn.Linear(40,2*width))
        self.effect=nn.Linear(4,2*width,bias=False)
        self.logq=nn.Parameter(torch.full((2,width),-3.))
        self.readout=nn.Sequential(nn.Linear(2*width,144),nn.SiLU(),nn.Linear(144,channels*N))
    def transition(self):
        a,b,c,d=self.motion
        return .96+.075*a.tanh(), .25*b.tanh(), .2*c.tanh(), .95+.075*d.tanh()
    def forward(self,history,plans):
        prev=pad(history[:,:-1,:-1],(0,0,1,0))
        evidence=self.task(torch.cat((prev,history),-1))
        mu,raw=evidence.chunk(2,-1)
        weight=softplus(raw)
        def window(z):
            total=z.cumsum(1)
            return total-pad(total[:,:-12],(0,0,12,0))[:,:total.shape[1]]
        prec=1+window(weight)
        context=window(mu*weight)/prec
        offset=self.effect(context)
        noise=(1/prec)@self.effect.weight.square().T
        field,raw=self.obs(history[:,:,:-1]).chunk(2,-1)
        R=softplus(raw)+1e-4
        act=self.control(history[:,:,-1:])+offset
        o=torch.zeros_like(field[:,0]);mem=o.clone()
        p,q=torch.ones_like(o),torch.ones_like(o);cross=o.clone()
        a,b,c,d=self.transition()
        var1,var2=softplus(self.logq)
        filtered=[]
        for k in range(history.shape[1]):
            if k:
                u,v=act[:,k].chunk(2,-1)
                o,mem=a*o+b*mem+u,c*o+d*mem+v
                u,v=noise[:,k].chunk(2,-1)
                p,q,cross=(a*a*p+2*a*b*cross+b*b*q+var1+u,
                           c*c*p+2*c*d*cross+d*d*q+var2+v,
                           a*c*p+(a*d+b*c)*cross+b*d*q)
            total=p+R[:,k]
            gain=p/total
            kg=cross/total
            innovation=field[:,k]-o
            o=o+gain*innovation;mem=mem+kg*innovation
            p,q,cross=p*(1-gain),q-kg*cross,cross*(1-gain)
            filtered.append(torch.cat((o,mem),-1))
        o,mem=torch.stack(filtered,1).chunk(2,-1)
        predictions=[]
        for h in range(4):
            u,v=(self.control(plans[:,:,h:h+1])+offset).chunk(2,-1)
            o,mem=a*o+b*mem+u,c*o+d*mem+v
            if h in (0,3):
                predictions.append(self.readout(torch.cat((o,mem),-1)))
        return torch.stack(predictions,2).reshape(*plans.shape[:2],2,self.channels,N)
