"""Use frozen neural observers in precisely the same planning and scoring implementation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from matched_control import OUT, SPLITS, episode
from matched_learning import LearnedObserver, RUNS, SEEDS
from world import N, SYSTEMS


class NeuralPlanner:
    def __init__(self, system, seed):
        net = LearnedObserver(N if system == "burgers" else 2*N)
        params = torch.load(RUNS/f"{system}_{seed}"/"best.pt",weights_only=True,map_location="cpu")
        net.load_state_dict(params)
        self.initial = params["initial"].double().numpy()[None,:]
        def linear(name):
            return (params[name+".weight"].double().numpy().T.copy(),
                    params[name+".bias"].double().numpy())
        self.motion = linear("dynamics")
        self.readout = linear("decode")
        self.in1 = linear("innovation.0")
        self.in2 = linear("innovation.2")
        # Validate the actual NumPy deployment maps against the saved PyTorch model.
        rng = np.random.default_rng(401)
        h,y,a = (rng.normal(size=(3,k)) for k in (48,N,1))
        m = (rng.uniform(size=y.shape)<.2).astype(float)
        ht,at,yt,mt = map(torch.from_numpy,(h,a,y,m))
        with torch.no_grad():
            net.double()
            pairs = [(self.step(h,a[:,0]),net.step(ht,at)),(self.decode(h),net.decode(ht)),
                     (self.correct(h,y,m),net.correct(ht,yt,mt))]
            for actual,ref in pairs:
                np.testing.assert_allclose(actual,ref.numpy(),rtol=1e-11,atol=1e-11)

    def step(self,state,actions):
        a = actions.reshape(-1,1)
        inputs = np.concatenate((state,a,state*a),axis=1)
        weight,bias = self.motion
        return state+.2*np.tanh(inputs@weight+bias)

    def decode(self,state):
        weight,bias = self.readout
        return state@weight+bias

    def correct(self,state,reading,mask):
        residual = mask*(reading-self.decode(state)[:,:N])
        inputs = np.concatenate((state,residual,mask),axis=1)
        hidden = inputs@self.in1[0]+self.in1[1]
        hidden = hidden/(1+np.exp(-hidden))
        return state+np.tanh(hidden@self.in2[0]+self.in2[1])


class NeuralFilter:
    def __init__(self,model):
        self.model = model
        self.x = model.initial.copy()

    def update_self(self, mask, previous):
        self.x = self.model.step(self.x, previous)
        prediction = self.model.decode(self.x)[:, :N]
        self.x = self.model.correct(self.x, prediction, mask)

    def update(self,reading,mask,previous):
        if previous is not None:
            self.x = self.model.step(self.x,previous)
        self.x = self.model.correct(self.x,reading,mask)


def batch(job):
    system,seed,split,ids = job
    torch.set_num_threads(1)
    model = NeuralPlanner(system,seed)
    return [dict(seed=seed,**r) for i in ids
            for r in episode(system,split,int(i),model,lambda:NeuralFilter(model))]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=("fd","spectral"))
    p.add_argument("--workers",type=int,default=8)
    args = p.parse_args()
    start = SPLITS[args.split][0]
    groups = np.array_split(np.arange(start,start+128),8)
    jobs = [(s,seed,args.split,g) for s in SYSTEMS for seed in SEEDS for g in groups]
    with ProcessPoolExecutor(args.workers) as pool:
        df = pd.DataFrame(r for block in pool.map(batch,jobs) for r in block)
    df.to_csv(OUT/f"neural_{args.split}.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    print(df.groupby(["system","layout","policy"]).J.mean().unstack())
    print("timeouts",df.timeouts.sum(),"max_ms",df.peak_ms.max())
