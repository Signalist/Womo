"""Evaluator/train-data simulator. Planners receive target states, never the witness."""
import json
from pathlib import Path
import numpy as np
from numba import njit
from physics import coordinates, evolve, initial

cfg=json.loads(Path(__file__).with_name('config.json').read_text())
dt=cfg['dt']
n=cfg['grid']
basis=np.array([np.sin(coordinates(n)),np.cos(2*coordinates(n))])
coef=np.array([cfg['nu'],-1.,0.,0.,0.,0.,0.])
def stream(seed,kind):
    return np.random.default_rng(np.random.SeedSequence([seed,kind]))
@njit(cache=True)
def advance(states,actions,coeff,modes,interval,substeps):
    out=np.empty_like(states)
    for i in range(len(states)):
        f=actions[i,0]*modes[0]+actions[i,1]*modes[1]
        out[i]=evolve(states[i],coeff,f,interval,1,substeps)[1]
    return out
def numeric(u,a):
    return advance(np.ascontiguousarray(u),np.ascontiguousarray(a),coef,basis,dt,cfg['solver_substeps'])
def truth_path(u,actions):
    v=np.broadcast_to(u,(len(actions),n)).copy()
    states=[]
    for a in actions.transpose(1,0,2):
        v=numeric(v,a);states.append(v)
    return np.stack(states,axis=1)
def train_actions(seed):
    g=stream(seed,2); t=np.arange(cfg['segments']); arr=np.zeros((8,len(t),2))
    for i in range(1,8):
        mag=g.uniform(.28,.95)
        axis=(i%2)*np.ones_like(t) if i<=4 else (t+i)%2
        sign=(-1.)**(i+(t//(1+i%3) if i>=3 else 0))
        arr[i,t,axis]=mag*sign
    return arr
def episode(seed):
    u=initial(stream(seed,1).random(6),n)
    g=stream(seed,3)
    # Both actuators active throughout. Independent sign changes create an unseen family.
    a=g.choice([-1.,1.],(cfg['segments'],2))*g.uniform(.35,.95,(cfg['segments'],2))
    return u,truth_path(u,a[None])[0],a
def cost(paths,actions,target):
    mse=np.mean((paths-target)**2,axis=-1)
    energy=np.sum(actions**2,axis=-1)
    return dt*(mse+cfg['energy_weight']*energy).sum(-1)+cfg['terminal_weight']*mse[:,-1]
