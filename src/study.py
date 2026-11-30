"""SIMP/OC trajectories, stored at every real solve so budgets can be replayed."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import resource
import time
from time import perf_counter as now
import numpy as np
from scipy.ndimage import gaussian_filter

from elasticity import Condition, Mesh, oc, volume_fit
from reference import Reference


def trajectory(mesh,x,steps,ramp=False):
    xs, values, valid, profiles, elapsed, updates = [],[],[],[],[],[]
    start=now()
    for k in range(steps):
        p=min(3.,1.+k/6) if ramp else 3.
        J,g,u,rho,en=mesh.solve(x,p,profiles)
        ok=mesh.connected(rho) and rho.mean()<=mesh.c.volume+1e-7
        values.append(J)
        valid.append(ok and p==3.)
        xs.append(x)
        elapsed.append(now()-start)
        if k+1<steps:
            tick=now()
            x=oc(mesh,x,g)
            updates.append(now()-tick)
    return dict(x=np.stack(xs),J=np.array(values),valid=np.array(valid),t=np.array(elapsed),
                profile=np.sum(profiles,axis=0),oc_s=sum(updates))


def timer(f,*args):
    start=now()
    return f(*args),now()-start


def save_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False))


def validate(ref,mesh,x):
    rho=mesh.H@x
    j,_=ref.solve(rho)
    return j,mesh.connected(rho) and rho.mean()<=mesh.c.volume+1e-7


def start_bank():
    densities,features,rows=[],[],[]
    for seed in range(2000,2040):
        c=Condition.draw(seed)
        mesh=Mesh(16,c)
        tr=trajectory(mesh,np.full(512,c.volume),55)
        densities.append(tr['x'][-1])
        features.append(c.features())
        rows.append(dict(**asdict(c),J=tr['J'][-1],t=tr['t'][-1],ok=bool(tr['valid'][-1])))
    np.savez('data/bank.npz',x=densities,features=features)
    save_json('data/manifests/bank.json',rows)


def rank_ids(bank,c):
    return np.argsort(np.linalg.norm(bank['features']-c.features(),axis=1))[:4]


def retrieve(mesh,x):
    return volume_fit(mesh,.8*x+.2*mesh.c.volume)


def coarse_start(mesh):
    coarse=Mesh(8,mesh.c)
    x=trajectory(coarse,np.full(128,mesh.c.volume),22)['x'][-1]
    return volume_fit(mesh,np.repeat(np.repeat(x.reshape(8,16),2,axis=0),2,axis=1).ravel()*.8+.2*mesh.c.volume)


def random_start(mesh,seed):
    noise=gaussian_filter(np.random.default_rng(seed).normal(size=(16,32)),1.)
    return volume_fit(mesh, mesh.c.volume+.13*noise.ravel()/noise.std())


def run_problem(seed,split,bank):
    c=Condition.draw(seed)
    mesh,mesh_s=timer(Mesh,16,c)
    ref,ref_setup=timer(Reference,16,c)
    ids,lookup=timer(rank_ids,bank,c)
    records={}
    uniform=np.full(512,c.volume)
    initial={'uniform':(uniform,0.),'coarse':timer(coarse_start,mesh)}
    for k,idx in enumerate(ids):
        x,cost=timer(retrieve,mesh,bank['x'][idx])
        initial[f'r{k}']=(x,cost+lookup)
    if split=='dev':
        initial.update(random=timer(random_start,mesh,seed+7000),random2=timer(random_start,mesh,seed+8000),
                       ramp=(uniform,0.))
    # Long references run independently of the evaluated trajectories.
    ref_path=trajectory(mesh,uniform,90)
    ref_j,ref_ok=validate(ref,mesh,ref_path['x'][-1])
    for name in np.random.default_rng(seed+50).permutation(list(initial)):
        x,setup=initial[name]
        tr=trajectory(mesh,x,36,ramp=name=='ramp')
        records[name]=(tr,setup)
    # Best known feasible among the long run and all budgeted branches. Sealed
    # after trajectories; never visible to scoring, start generation, or OC.
    feasible=[tr['J'][tr['valid']].min() for tr,_ in records.values() if any(tr['valid'])]
    if ref_ok:
        feasible.append(ref_j)
    best=min(feasible)
    target=1.05*best
    branch={}
    trace={}
    witness={}
    for name,(tr,setup) in records.items():
        hit=np.flatnonzero(tr['valid']&(tr['J']<=target))
        i=int(hit[0]) if len(hit) else 35
        (vj,vok),elapsed=timer(validate,ref,mesh,tr['x'][i])
        ok=bool(len(hit) and vok and vj<=target*(1+1e-9))
        if bool(len(hit))!=ok:
            raise ValueError('independent verification disagrees',seed,name)
        final,finalok=validate(ref,mesh,tr['x'][-1])
        if not np.isclose(final,tr['J'][-1],rtol=1e-6):
            raise ValueError('final solver mismatch',seed,name)
        branch[name]=dict(hit=ok,n=i+1,J0=tr['J'][0],J_hit=vj,final=final,final_feasible=bool(finalok),
            setup=setup,verify=elapsed,hit_s=mesh_s+setup+tr['t'][i]+ref_setup+elapsed,
            all_s=mesh_s+setup+tr['t'][-1],profile=tr['profile'].tolist(),oc_s=tr['oc_s'])
        for key in ['J','valid','t']:
            trace[name+'_'+key]=tr[key]
        witness[name+'_hit']=tr['x'][i]
        witness[name+'_final']=tr['x'][-1]
    folder=Path('runs')/split
    np.savez_compressed(folder/f'{seed}.npz',**trace,**witness)
    return dict(**asdict(c),ids=ids.tolist(),mesh_s=mesh_s,ref_setup=ref_setup,best=best,reference=ref_j,
                reference_ok=bool(ref_ok),threshold=target,reference_s=ref_path['t'][-1],branch=branch)


def execute(stage):
    start=now()
    cpu=time.process_time()
    if stage=='bank':
        start_bank()
    else:
        folder=Path('runs')/stage
        folder.mkdir(exist_ok=True)
        with np.load('data/bank.npz') as f:
            bank={k:f[k] for k in f.files}
        first,count={'dev':(1000,32),'test':(10000,128),'select':(4000,16)}[stage]
        for seed in range(first,first+count):
            result=run_problem(seed,stage,bank)
            save_json(folder/f'{seed}.json',result)
            if (seed-first+1)%8==0:
                print(stage,seed,round(now()-start,2),flush=True)
    save_json('runs/'+stage+'_cost.json',dict(wall=now()-start,cpu=time.process_time()-cpu,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,pid=os.getpid()))
    print(stage,'ok',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['bank','dev','select','test'])
    execute(p.parse_args().stage)
