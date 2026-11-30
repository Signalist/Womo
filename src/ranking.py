"""RBF value, directional-Hermite and finite-response fits for the same four starts."""
from pathlib import Path
import json
import os
from time import perf_counter as now, process_time
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from study import rank_ids,retrieve,Condition,Mesh,timer,save_json


def features(mesh,x):
    pooled=x.reshape(8,2,8,4).mean(axis=(1,3)).ravel()/8
    return np.r_[pooled,mesh.c.features()]


def kernel(a,b):
    return np.exp(-cdist(a,b,'sqeuclidean')/(2*.38**2))


def fit(a,y):
    K=kernel(a,a)
    mean=y.mean(axis=0)
    coef=solve(K+1e-4*np.eye(len(K)),y-mean,assume_a='pos')
    return coef,mean


def cross(a,b,v):
    # Derivative at the second argument in its design-specific direction.
    dots=(a@v.T-(b*v).sum(axis=1))/.38**2
    return kernel(a,b)*dots


def train(seed,bank):
    start=now()
    cpu=process_time()
    z,direction,U,delta,du,J=[],[],[],[],[],[]
    for uid in range(30000+100*seed,30048+100*seed):
        c=Condition.draw(uid)
        mesh=Mesh(16,c)
        anchor=np.full(512,c.volume)
        ja,_,ua,_,_=mesh.solve(anchor)
        z.append(features(mesh,anchor))
        U.append(ua)
        J.append(np.log(ja))
        delta.append(np.zeros_like(ua))
        for idx in rank_ids(bank,c):
            x=retrieve(mesh,bank['x'][idx])
            (j,_,u,_,_),derivative=mesh.solve(x,tangent=anchor-x)
            z.append(features(mesh,x))
            direction.append(features(mesh,anchor)-z[-1])
            U.append(u)
            delta.append(u-ua)
            du.append(derivative)
            J.append(np.log(j))
    data_s=now()-start
    z,U,delta,J,v,du=map(np.array,[z,U,delta,J,direction,du])
    nonuniform=np.arange(len(z))%5!=0
    s=z[nonuniform]
    coefs={}
    fits={}
    for name,target in [('scalar',J),('forward',U),('response',delta)]:
        tick=now()
        coefs[name],coefs[name+'_mean']=fit(z,target)
        fits[name]=now()-tick
    tick=now()
    D=cross(z,s,v)
    proj=(s@v.T-(s*v).sum(axis=1))/.38**2
    hess=kernel(s,s)*(v@v.T/.38**2+proj*proj.T)
    H=np.block([[kernel(z,z),D],[D.T,hess]])+np.eye(len(z)+len(s))*1e-4
    mean=U.mean(axis=0)
    coefs['hermite']=solve(H,np.vstack([U-mean,du]),assume_a='pos')
    coefs['hermite_mean']=mean
    fits['hermite']=now()-tick
    np.savez('data/model'+str(seed)+'.npz',z=z,s=s,v=v,**coefs)
    return dict(seed=seed,conditions=48,factorizations=240,tangent_rhs=192,data_s=data_s,fit_s=fits,
                wall=now()-start,cpu=process_time()-cpu)


def bank_load():
    with np.load('data/bank.npz') as f:
        return dict(f.items())


def train_all():
    bank=bank_load()
    rows=[train(seed,bank) for seed in range(5)]
    start=now()
    z,y=[],[]
    for path in sorted(Path('runs/dev').glob('*.json')):
        row=json.loads(path.read_text())
        mesh=Mesh(16,Condition.draw(row['seed']))
        for i,idx in enumerate(row['ids']):
            z.append(features(mesh,retrieve(mesh,bank['x'][idx])))
            y.append(row['branch']['r'+str(i)]['n'])
    z,y=np.array(z),np.array(y)
    coef,mean=fit(z,y)
    np.savez('data/downstream.npz',z=z,coef=coef,mean=mean)
    save_json('runs/train_cost.json',dict(fits=rows,downstream_fit_and_inputs_s=now()-start))


def model_score(model,kind,mesh,xs):
    values = xs if kind in ['scalar','response'] else [*xs,np.full(512,mesh.c.volume)]
    z=np.stack([features(mesh,x) for x in values])
    k=kernel(z,model['z'])
    if kind=='hermite':
        k=np.hstack((k,cross(z,model['s'],model['v'])))
    field=k@model[kind]+model[kind+'_mean']
    if kind=='scalar':
        return np.exp(field)
    work=field@mesh.force
    return work if kind=='response' else work[:-1]-work[-1]


def simple_scores(kind,mesh,xs):
    anchor=np.full(512,mesh.c.volume)
    if kind=='coarse_score':
        coarse=Mesh(8,mesh.c)
        projected=[(mesh.H@x).reshape(8,2,16,2).mean(axis=(1,3)).ravel() for x in xs]
        return np.array([coarse.solve(x)[0] for x in projected])
    j,g,*_=mesh.solve(anchor)
    return np.array([j+g@(x-anchor) for x in xs])


def score_problem(row,bank,models,down):
    mesh=Mesh(16,Condition.draw(row['seed']))
    def prepare():
        return [retrieve(mesh,bank['x'][i]) for i in rank_ids(bank,mesh.c)]
    xs,prep=timer(prepare)
    out={}
    def record(kind,fn,*args):
        pred,seconds=timer(fn,*args)
        out[kind]=dict(index=int(np.argmin(pred)),prediction=pred.tolist(),seconds=seconds+prep)
    for kind in ['linear','coarse_score']:
        record(kind,simple_scores,kind,mesh,xs)
    for seed,m in enumerate(models):
        for kind in ['scalar','forward','hermite','response']:
            record(kind+str(seed),model_score,m,kind,mesh,xs)
    def predict_steps():
        z=np.stack([features(mesh,x) for x in xs])
        return kernel(z,down['z'])@down['coef']+down['mean']
    record('downstream',predict_steps)
    # Separate exact rankings; charge 3 extra fine factorizations and reuse
    # first state and gradient of the winner in the paid fine selector.
    trace=np.load(Path('runs')/row['_split']/(str(row['seed'])+'.npz'))
    js=np.array([row['branch']['r'+str(i)]['J0'] for i in range(4)])
    i=int(np.argmin(js))
    extra=sum(trace[f'r{k}_t'][0] for k in range(4) if k!=i)
    out['fine_paid']=dict(index=i,prediction=js.tolist(),seconds=prep+float(extra))
    out['fine_free']=dict(index=i,prediction=js.tolist(),seconds=row['branch']['r'+str(i)]['setup'])
    return out


def score(split):
    start=now()
    cpu=process_time()
    bank=bank_load()
    def load(name):
        with np.load('data/'+name+'.npz') as f:
            return dict(f.items())
    models=[]
    times=[]
    for seed in range(5):
        m,t=timer(load,'model'+str(seed))
        models.append(m)
        times.append(t)
    down,tc=timer(load,'downstream')
    output={}
    for path in sorted((Path('runs')/split).glob('*.json')):
        row=json.loads(path.read_text())
        row['_split']=split
        output[str(row['seed'])]=score_problem(row,bank,models,down)
    save_json('results/'+split+'_scores.json',output)
    save_json('runs/'+split+'_score_cost.json',dict(wall=now()-start,cpu=process_time()-cpu,load_s=times,down_load_s=tc))


if __name__=='__main__':
    import sys
    train_all() if sys.argv[1]=='train' else score(sys.argv[1])
