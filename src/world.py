"""Periodic dimensionless PDEs; the evaluator alone owns full simulated trajectories."""
import numpy as np
from pathlib import Path
import argparse
import hashlib
import json

N = 32
DT = .08
STEPS = 60
SIGMA = .018
SYSTEMS = ('burgers', 'reaction')
REGIMES = ('fixed', 'slow', 'jump', 'return')
# ID streams are disjoint across splits. All random quantities get their own stream.
SPLITS = dict(train=(10000,1024), val=(20000,96), pilot=(30000,32),
              test=(40000,128), confirm=(50000,128))

def grid(n):
    return np.arange(n) * (2*np.pi/n)

def forcing(x):
    return .8*np.cos(x) + .35*np.sin(2*x)

def rhs(state, action, gain, system, extra=False):
    n = state.shape[-1]
    dx = 2*np.pi/n
    hi, lo = np.roll(state,-1,-1), np.roll(state,1,-1)
    lap = (hi+lo-2*state)/dx**2
    u = state[:,0]
    drive = action[:,None] * forcing(grid(n))
    if system == 'burgers':
        du = .043*lap[:,0] - (hi[:,0]**2-lo[:,0]**2)/(4*dx) + gain[:,None]*drive
        if extra:
            du -= .16*u
        return du[:,None]
    v = state[:,1]
    du = .055*lap[:,0] + .42*u - .38*u**3 - .7*v + gain[:,None]*drive*(1+.25*u) + .07*drive
    dv = .032*lap[:,1] + .52*u - .44*v
    if extra:
        dv += .16*np.tanh(2*u)
    return np.stack((du,dv),1)

def advance(state, action, gain, system, steps=4, extra=False):
    h = DT/steps
    for _ in range(steps):
        k = rhs(state,action,gain,system,extra)
        state = state + h*rhs(state+.5*h*k,action,gain,system,extra)
    return state

def parameters(i, system, n, regime=None):
    s, g, a, m, noise = [np.random.default_rng(k) for k in np.random.SeedSequence([i,system=='reaction']).spawn(5)]
    x = grid(n)
    c = 1 + int(system=='reaction')
    init = s.normal(0,.18,(c,1)) + np.zeros((c,n))
    for k in range(1,6):
        init += (.39/k**.85)*(s.normal(size=(c,1))*np.cos(k*x)+s.normal(size=(c,1))*np.sin(k*x))
    g0, g1 = g.uniform(.35,1.75,2)
    j, back = int(g.integers(17,27)), int(g.integers(37,47))
    regime = REGIMES[i%4] if regime is None else regime
    t = np.arange(STEPS)
    fraction = {'fixed':0*t,'slow':np.clip((t-j)/16,0,1),'jump':(t>=j),'return':(t>=j)&(t<back)}[regime]
    gain = g0+(g1-g0)*fraction
    actions = []
    for cycle in range(3):
        sign = a.choice([-1,1])
        amp = a.uniform(.65,1.)
        actions.extend([sign*amp*(-1)**k for k in range(15)])
        actions.extend([a.choice([-1,1])*amp]*5)
    # Disjoint banks; random locations independent of physical settings and actions.
    banks = m.choice(N,8,replace=False).reshape(2,4)
    masks = np.zeros((2,STEPS+1,N),bool)
    tt = np.arange(STEPS+1)
    for v, bank in enumerate((tt%2, ((tt+1)//2)%2)):
        masks[v,tt[:,None],banks[bank]] = True
    return init,np.array(actions),gain,masks,noise.normal(0,SIGMA,(STEPS+1,N)),j,back

def generate(system, ids, n=64, substeps=4, extra=False):
    args = [parameters(int(i),system,n) for i in ids]
    init, actions, gains, masks, noise, j, back = (np.stack(v) for v in zip(*args))
    state = init
    states = [state[...,::n//N].copy()]
    for t in range(STEPS):
        state = advance(state,actions[:,t],gains[:,t],system,substeps,extra)
        states.append(state[...,::n//N].copy())
    states = np.stack(states,1)
    assert np.isfinite(states).all()
    return dict(x=states.astype('f'), a=actions.astype('f'), gain=gains.astype('f'), mask=masks,
                noisy=(states[:,:,0]+noise).astype('f'), j=j,back=back,ids=np.array(ids))

def build(system,split):
    start,count=SPLITS[split]
    fn=Path(f'data/{system}_{split}.npz')
    if fn.exists():
        raise FileExistsError(fn)
    n,k=(128,12) if split in ("test","confirm") else (64,4)
    chunks=[generate(system,group,n,k) for group in np.array_split(np.arange(start,start+count),max(1,count//64))]
    np.savez(fn,**{k:np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]})
    print(fn,hashlib.sha256(fn.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=SPLITS)
    args=p.parse_args()
    for system in SYSTEMS:
        build(system,args.split)
