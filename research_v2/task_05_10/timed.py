"""Separate soft-latency comparison. Always complete one population, then admit by measured time."""
import json
from pathlib import Path
import time
import numpy as np
from control_env import cfg,cost,dt,episode,numeric,stream
from planning import rollout

def main():
    methods=['linear','direct','direct_pair','structured','structured_pair','numerical']
    weights=dict(np.load('weights.npz'));rows=[];budget=cfg['time_slice_s'];steps=cfg['segments']
    for seed in range(cfg['test_first'],cfg['test_first']+cfg['test_count']):
        u,target,witness=episode(seed);h=cfg['horizon'];pop=cfg['population']
        noise=stream(seed,23).normal(size=(steps,256,pop,h,2))
        for m in np.roll(methods,seed%len(methods)):
            # Warm FFT/compiled dispatch before measuring deployment latency.
            rollout(m,u,np.zeros((pop,h,2)),weights)
            state=u.copy();states=[];actions=[];lat=[];work=[];warm=np.zeros((h,2));invalid=0
            for k in range(steps):
                window=target[k:k+h];l=len(window);start=time.perf_counter()
                mu=warm[:l].copy();scale=np.full((l,2),.65);best=np.zeros_like(mu);vbest=np.inf;last=0.
                generations=0
                while generations<len(noise[k]) and (generations==0 or time.perf_counter()-start+1.15*last<budget):
                    t=time.perf_counter();z=noise[k,generations,:,:l]
                    a=np.clip(mu+scale*z,-1,1);a[0]=mu;a[1]=best
                    p=rollout(m,state,a,weights);value=cost(p,a,window)
                    bad=~np.isfinite(value)|(np.max(abs(p),axis=(1,2))>cfg['invalid_field_abs'])
                    value[bad]=np.inf;invalid+=int(bad.sum())
                    idx=np.argsort(value)[:cfg['elites']]
                    if value[idx[0]]<vbest:best=a[idx[0]].copy();vbest=value[idx[0]]
                    mu=a[idx].mean(0);scale=np.maximum(.12,a[idx].std(0));generations+=1;last=time.perf_counter()-t
                lat.append(time.perf_counter()-start);work.append(generations*pop*l)
                warm.fill(0);warm[:l-1]=best[1:]
                state=numeric(state[None],best[:1])[0];states.append(state);actions.append(best[0])
            path=np.array(states);actions=np.array(actions);err=np.mean((path-target)**2,axis=-1)
            fail=bool(not np.isfinite(path).all() or np.max(abs(path))>cfg['invalid_field_abs'])
            rows.append(dict(seed=seed,method=str(m),objective=float(cost(path[None],actions[None],target)[0]) if not fail else cfg['failed_cost'],
                             terminal=float(np.sqrt(err[-1])),success=bool(not fail and np.sqrt(err[-1])<=cfg['terminal_rms_success'] and err.mean()<=cfg['mean_tracking_mse_success']),
                             failed=fail,invalid_candidates=invalid,model_transitions=sum(work),latencies=lat,actions=actions.tolist()))
    Path('timed.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
if __name__=='__main__':main()
