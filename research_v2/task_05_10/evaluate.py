import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import warnings
import numpy as np
from scipy.stats import spearmanr
from control_env import cfg,cost,dt,episode,n,numeric,stream,truth_path
from planning import cem,classical,rollout

def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
def offline(u,target,seed,w):
    g=stream(seed,21);h=cfg['horizon'];count=cfg['offline_candidates']
    a=g.uniform(.25,1,(count,h,2))*g.choice([-1,1],(count,h,2))
    bank=np.concatenate([a,a*[1,0],a*[0,1],np.zeros_like(a)])
    truth=truth_path(u,bank);ref=cost(truth[:count],a,target[:h])
    def differences(p):
        both,one,two,zero=np.split(p,4,axis=0)
        return both-zero,both-one-two+zero
    resp,inter=differences(truth);out={}
    for m in cfg['methods']:
        p=rollout(m,u,bank,w);r,i=differences(p);v=cost(p[:count],a,target[:h])
        dtie=np.ptp(v)<1e-15
        order=np.argsort(v);rank=0. if dtie else float(spearmanr(v,ref).statistic)
        out[m]=dict(field=relative(p[:count],truth[:count]),response=relative(r,resp),interaction=relative(i,inter),
            interaction_abs=float(np.sqrt(np.mean((i-inter)**2))),interaction_true_rms=float(np.sqrt(np.mean(inter**2))),
            first_interaction=float(np.sqrt(np.mean(i[:,0]**2))),zero=relative(p[-count:],truth[-count:]),rank=rank,
            regret=float(ref[order[0]]-ref.min()),elite_regret=float(ref[order[:4]].mean()-np.sort(ref)[:4].mean()),
            action_response_rms=float(np.sqrt(np.mean(r**2))),rank_tied=bool(dtie))
    return out,dict(bank=a,bank_ref=ref)
def run(seed):
    weights=dict(np.load('weights.npz'));u,target,witness=episode(seed)
    off,bank=offline(u,target,seed,weights);p=cfg['population'];iters=cfg['iterations'];h=cfg['horizon'];steps=cfg['segments']
    draws=stream(seed,20).normal(size=(steps,iters,p,h,2))
    records=[];archive=dict(target=target,witness=witness,u0=u,**bank)
    for m in np.roll(cfg['methods'],seed%len(cfg['methods'])):
        m=str(m);state=u.copy();warm=np.zeros((h,2));states=[];acts=[];invalid=0;calls=0;latencies=[];env_s=0.
        for k in range(steps):
            window=target[k:k+h];tic=time.perf_counter()
            if m=='linear_mpc':
                plan=classical(state,window);calls+=(1+2*len(window))*len(window)
            else:
                plan,bad=cem(m,state,window,draws[k],warm,weights);invalid+=bad
                calls+=iters*p*len(window)
            latencies.append(time.perf_counter()-tic)
            warm.fill(0.);warm[:len(plan)-1]=plan[1:]
            tic=time.perf_counter();state=numeric(state[None],plan[:1])[0];env_s+=time.perf_counter()-tic
            states.append(state);acts.append(plan[0])
        path=np.array(states);actions=np.array(acts);err=np.mean((path-target)**2,axis=-1)
        fail=bool(not np.isfinite(path).all() or np.max(abs(path))>cfg['invalid_field_abs'])
        value=float(cost(path[None],actions[None],target)[0]) if not fail else cfg['failed_cost']
        records.append(dict(seed=seed,method=m,objective=value,terminal=float(np.sqrt(err[-1])),tracking=float(dt*err.sum()),
            energy=float(dt*np.sum(actions**2)),success=bool(not fail and np.sqrt(err[-1])<=cfg['terminal_rms_success'] and err.mean()<=cfg['mean_tracking_mse_success']),
            failed=fail,invalid_candidates=invalid,planning_s=sum(latencies),latencies=latencies,plant_s=env_s,model_transitions=calls,
            planner_updates=steps,**off[m]))
        archive[m+'_path']=path;archive[m+'_actions']=actions
    return seed,records,archive
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['dev','test']);p.add_argument('--workers',type=int,default=3)
    args=p.parse_args();start=cfg[args.stage+'_first'];count=cfg[args.stage+'_count']
    dest=Path('outputs')/args.stage;dest.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(args.workers) as ex,(dest/'metrics.jsonl').open('w') as f:
        for seed,rows,archive in ex.map(run,range(start,start+count)):
            np.savez_compressed(dest/f'{seed}.npz',**archive)
            for r in rows:f.write(json.dumps(r,allow_nan=False)+'\n')
            print(seed,len(rows),flush=True)
if __name__=='__main__':main()
