"""Substitute the packet in the native restart and retain sufficient statistics for its value."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from packet_data import MODELS,STAGES,STARTS,cases,location
from wake_stats import OUT

BANK = Path("cache/icml/packet-bank")


def phase_masks(scene,sim,shape):
    key = hashlib.sha256(f"packet-v1/{scene}/{sim}".encode()).digest()
    a,b = np.random.default_rng(int.from_bytes(key[:16],"little")).choice(16,2,replace=False)
    y,x = np.indices(shape)
    phase = y%4*4+x%4
    return phase==a,phase==b


def mse(x): return np.mean(np.square(x),dtype=np.float64)


def inner(a,b): return np.mean(a*b,dtype=np.float64)


class Native:
    def __init__(self,scene,model):
        self.scene = scene
        if scene=="convection":
            from buoyancy_eval import load_model,scales
            self.net = load_model(model)
            self.mu,self.sd = scales()
        else:
            from selection_forecasts import Operator
            self.net = Operator(scene,model,(20,64,128 if scene=="foil" else 64))

    @torch.inference_mode()
    def issue(self,prefix,packet,mask):
        if self.scene=="convection":
            from buoyancy_eval import advance
            p = torch.from_numpy(prefix.copy())
            hist = (p-self.mu)/self.sd
            pred = advance(self.net,hist,4)
            own = pred.clone()
            carry = pred.clone()
            carry[...,2:][:,mask] = (p[-1,...,2:][mask]-self.mu[2:])/self.sd[2:]
            own[...,2:][:,mask] = (torch.from_numpy(packet.copy())-self.mu[2:])/self.sd[2:]
            def future(z):
                v = advance(self.net,z,4)[...,2:]*self.sd[2:]+self.mu[2:]
                return v.numpy().astype(float)
            blind = future(pred)
            return dict(B=blind,S=blind,C=future(carry),O=future(own))
        p = np.pad(prefix,((0,0),(0,0),(0,0),(0,1)))
        pred = self.net(p,())
        restart = np.concatenate((p[10:],pred[:10]))
        carry = restart.copy()
        carry[10:,mask,:2] = prefix[-1,mask]
        own = restart.copy()
        own[10:,mask,:2] = packet
        def future(z): return self.net(z,())[:10,...,:2].astype(float)
        return dict(B=pred[10:,...,:2].astype(float),S=future(restart),C=future(carry),O=future(own))


def run(scene,stage,threads):
    from packet_stats import verify_lock
    if stage=="test": verify_lock(scene)
    torch.set_num_threads(threads)
    inp = pd.read_csv(OUT/f"packet_{scene}_{stage}_inputs.csv").set_index(["sim","start"])
    j = 2*STAGES.index(stage)
    starts = STARTS[scene][j:j+2]
    bank_hash = pd.read_csv(OUT/f"packet_{scene}_bank.csv").set_index(["sim","model"]).sha256 if stage!="bank" else None
    records = []
    swaps = []
    directional = []
    bank_info = []
    models = {m:Native(scene,m) for m in (*MODELS[scene],"persistence")}
    for r in cases(scene):
        sim = r["sim"]
        n = 4 if scene=="convection" else 20
        k = 4 if scene=="convection" else 10
        cached = {}
        for w,t in enumerate(starts):
            arr = np.load(location(scene,sim,t),mmap_mode="r")
            assert hashlib.sha256(arr).hexdigest()==inp.loc[(sim,t),"sha256"]
            uv = arr if scene=="convection" else arr[:,::2,::2]
            velocity = uv[...,-2:]
            refresh,audit = phase_masks(scene,sim,uv.shape[1:3])
            label = audit if stage=="pilot" else ~refresh
            truth = None if stage=="bank" else velocity[n+k:n+2*k,label].astype(float)
            for model,net in models.items():
                base = dict(scene=scene,sim=sim,group=r["group"],model=model)
                p = net.issue(uv[:n],velocity[n:n+k,refresh],refresh)
                assert all(np.isfinite(v).all() for v in p.values())
                delta = p["O"]-p["C"]
                file = BANK/scene/model/f"{sim}.npy"
                if stage=="bank":
                    if w==0:
                        cached[model] = delta
                    else:
                        mean = .5*(delta+cached.pop(model))
                        file.parent.mkdir(exist_ok=True,parents=True)
                        np.save(file,mean)
                        bank_info.append(dict(**base,sha256=hashlib.sha256(np.ascontiguousarray(mean)).hexdigest(),spread=mse(delta[:,~refresh]-mean[:,~refresh])))
                    continue
                bank = np.load(file,mmap_mode="r")
                assert hashlib.sha256(np.ascontiguousarray(bank)).hexdigest()==bank_hash.loc[(sim,model)]
                mean = bank[:,label]
                vals = {name:v[:,label] for name,v in p.items()}
                vals["K"] = vals["C"]+mean
                err = truth-vals["K"]
                d = delta[:,label]
                innov = d-mean
                losses = {name:mse(truth-v) for name,v in vals.items()}
                if model=="persistence":
                    assert len(set(losses.values()))==1 and mse(innov)==0.
                records.append(dict(**base,start=t,**losses,a=inner(err,innov),v=mse(innov)))
                if stage=="test":
                    if model!="persistence":
                        from directional_audit import score_window
                        sigma = .01*np.sqrt(mse(velocity[:n].astype(float)))
                        design = score_window(velocity[n+k:n+2*k],velocity[n-1],p["O"],p["C"]+bank,refresh,sigma)
                        directional.extend(dict(**base,start=t,**v) for v in design)
                    e=truth-vals["C"]
                    if w==0:
                        cached[model] = (e,d)
                    else:
                        e1,d1=cached.pop(model)
                        avg = .5*(d1+d)
                        own = .5*(mse(e1-d1)+mse(e-d))
                        swapped = .5*(mse(e1-d)+mse(e-d1))
                        centred = .5*(mse(e1-avg)+mse(e-avg))
                        cov = inner(e1-e,d1-d)
                        variance = mse(d1-d)/4
                        np.testing.assert_allclose([swapped-own,centred-own],[cov,cov/2-variance],rtol=1e-8,atol=1e-14)
                        swaps.append(dict(**base,own=own,swapped=swapped,centred=centred,cross=cov,variance=variance))
    if stage=="bank":
        pd.DataFrame(bank_info).to_csv(OUT/f"packet_{scene}_bank.csv",index=False)
    else:
        pd.DataFrame(records).to_csv(OUT/f"packet_{scene}_{stage}.csv",index=False)
        if swaps:
            pd.DataFrame(swaps).to_csv(OUT/f"packet_{scene}_swap.csv",index=False)
            pd.DataFrame(directional).to_csv(OUT/f"packet_{scene}_directions.csv",index=False)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("scene",choices=MODELS)
    arg.add_argument("stage",choices=STAGES)
    arg.add_argument("--threads",type=int,default=2)
    a=arg.parse_args()
    run(a.scene,a.stage,a.threads)
