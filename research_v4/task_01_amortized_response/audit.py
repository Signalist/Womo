import argparse
import csv
import json
from time import perf_counter
import numpy as np
from scipy.optimize import lsq_linear
from common import classical, cost, dt, goal, numeric, rollout, summarize_episode
from response import linearization, tangent

cfg = json.load(open('protocol.json'))

def bounded(u, target, a, y, jac, hold):
    weights = np.full(len(a),dt*hold)
    weights[-1] += 1
    weights = np.sqrt(weights/len(u))[:,None]
    penalty = np.sqrt(.002*dt*hold)
    matrix = np.vstack(((jac*weights).reshape(a.size,-1).T,penalty*np.eye(a.size)))
    rhs = np.r_[((target-y)*weights).ravel(),-penalty*a.ravel()]
    return lsq_linear(matrix,rhs,bounds=(-1-a.ravel(),1-a.ravel()),tol=1e-8).x.reshape(a.shape)

def select(u,target,hold,method):
    t0=perf_counter()
    zeros=np.zeros((len(target),2))
    linear,jac0=linearization(u,len(target),hold)
    a=bounded(u,target,zeros,linear,jac0,hold)
    t1=perf_counter()
    y=rollout(u,a[None],'burgers',hold,'numeric')[0] if method not in ('proposal','exact') else None
    t2=perf_counter()
    if method=='proposal':
        return a,dict(proposal=t1-t0,forward=0.,response=0.,opt=0.,check=0.,total=perf_counter()-t0)
    if method=='old_fd':
        eps=np.where(a.ravel()>0,-.015,.015)
        acts=a+np.diag(eps).reshape(-1,len(a),2)
        jac=(rollout(u,acts,'burgers',hold,'numeric')-y)/eps[:,None,None]
    elif method=='exact':
        values=tangent(u,a,hold)
        y,jac=values[0],values[1:]
    elif method=='coarse':
        jac=tangent(u,a,hold,True)[1:]
    elif method=='reuse':
        jac=jac0
    else:
        raise ValueError(method)
    t3=perf_counter()
    shift=bounded(u,target,a,y,jac,hold)
    t4=perf_counter()
    probes=np.clip(a+np.array([.5,1.])[:,None,None]*shift,-1,1)
    values=cost(rollout(u,probes,'burgers',hold,'numeric'),probes,target,hold)
    base=cost(y[None],a[None],target,hold)[0]
    best=a if base<=values.min() else probes[values.argmin()]
    return best,dict(proposal=t1-t0,forward=t2-t1,response=t3-t2,opt=t4-t3,check=perf_counter()-t4,total=perf_counter()-t0)

def episode(seed,hold,horizon,method):
    u,target,_=goal(seed,'burgers',hold)
    ys=[]; actions=[]; times=[]
    for s in range(6):
        a,t=select(u,target[s:s+horizon],hold,method)
        actions.append(a[0]); times.append(t)
        u=numeric(u[None],a[:1],'burgers',hold)[0]
        ys.append(u)
    actions=np.array(actions)
    assert np.abs(actions).max()<=1+1e-12
    return dict(seed=seed,hold=hold,horizon=horizon,method=method,
                **summarize_episode(np.array(ys),actions,target,hold,1),
                **{k:1000*np.mean([t[k] for t in times]) for k in times[0]},
                deadline_misses=sum(t['total']>(.010101345 if hold==1 else .023576559) for t in times),
                actions=json.dumps(actions.tolist()))

def check(seed,hold,h):
    u,t,_=goal(seed,'burgers',hold)
    a=classical(u,t[:h],'burgers',hold,1)
    nominal,j0=linearization(u,h,hold)
    np.testing.assert_allclose(a,bounded(u,t[:h],np.zeros_like(a),nominal,j0,hold),atol=1e-7)
    # Move to the interior for a two-sided check; the deployed FD instead turns inward.
    a=.85*a
    y=tangent(u,a,hold)
    np.testing.assert_allclose(y[0],rollout(u,a[None],'burgers',hold,'numeric')[0],atol=2e-12)
    rng=np.random.default_rng(seed)
    for i in range(3):
        d=rng.normal(size=a.shape);d/=np.linalg.norm(d)
        tic=perf_counter();jv=tangent(u,a,hold,directions=d[None])[1];elapsed=perf_counter()-tic
        np.testing.assert_allclose(jv,(y[1:]*d.reshape(-1,1,1)).sum(0),atol=1e-11)
        for eps in [1e-2,1e-4,1e-6]:
            diff=np.diff(rollout(u,a+np.array([-eps,eps])[:,None,None]*d,'burgers',hold,'numeric'),axis=0)[0]/(2*eps)
            yield dict(seed=seed,h=h,hold=hold,direction=i,eps=eps,jvp_ms=1000*elapsed,rel=np.linalg.norm(diff-jv)/np.linalg.norm(jv))

def write_rows(path,rows):
    with open(path,'x') as f:
        writer=None
        for r in rows:
            if writer is None:
                writer=csv.DictWriter(f,r.keys());writer.writeheader()
            writer.writerow(r)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage');args=parser.parse_args()
    stage=args.stage
    start,count=cfg[stage]
    u,t,_=goal(start,'burgers',3)
    for m in cfg['methods']:
        tic=perf_counter();select(u,t[:3],3,m);print('first decision',m,perf_counter()-tic,flush=True)
    if stage=='dev':
        write_rows('direction_checks.csv',(r for s in range(start,start+count) for k in cfg['hold'] for h in cfg['horizons'] for r in check(s,k,h)))
    if stage=='historical_replay':
        import sys
        from common import p1
        sys.path.insert(0,str(p1))
        from correction import episode as old_episode
        rows=(old_episode(s,k,927,'gn') for s in range(start,start+count) for k in cfg['hold'])
        with open('historical_replay.jsonl','x') as f:
            for r in rows: f.write(json.dumps(r)+'\n')
    else:
        write_rows(stage+'.csv',(episode(s,k,h,m) for s in range(start,start+count) for k in cfg['hold']
                   for h in cfg['horizons'] for m in np.roll(cfg['methods'],s%len(cfg['methods']))))
    print('completed',stage,count)

