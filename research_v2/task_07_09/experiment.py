"""Train/query with a restricted interface; evaluate only after each frozen decision."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from environment import Experiment,Evaluator,physical,pool,rng
from physics import initial
from policy import Planner,infer,weak

cfg=json.loads(Path('config.json').read_text())
def run_world(seed,family,level,methods,budgets,n,sigma,variant):
    designs=pool(seed)
    ic=np.array([initial(d,48) for d in designs])
    c=physical(seed,family,level)
    env=Experiment(designs,c,seed,n,sigma)
    evaluator=Evaluator(c,seed)
    core=cfg['working'][family]
    rows=[];trace=[]
    for method in np.roll(methods,seed%len(methods)):
        start=time.perf_counter(); planner=Planner(designs,ic)
        setup=time.perf_counter()-start
        ids=[];stats=[];sim_s=weak_s=fit_s=0.;acq_s=setup
        random=rng(seed,50)
        new=list(range(cfg['initial_count']));reasons=['shared_initial']*len(new)
        previous=set(core)
        while len(ids)<max(budgets):
            for i in new:
                obs,cost=env.ask(i);sim_s+=cost
                tic=time.perf_counter()
                g,energy=weak(obs,sigma)
                stats.append(g);weak_s+=time.perf_counter()-tic;ids.append(i)
            gs=np.array(stats);tic=time.perf_counter()
            base,wide,gate,details=infer(gs,energy,core,cfg)
            adaptive=method in ('adaptive','random_adapt','nocover')
            use=base if method=='fixedbase_active' or (adaptive and not gate) else wide
            selected=set(np.flatnonzero(use!=0).tolist())
            fit_s+=time.perf_counter()-tic
            common=dict(seed=seed,family=family,level=level,variant=variant,method=str(method),n=len(ids))
            trace.append(dict(**common,new_ids=new,reasons=reasons,gate=gate,selected=sorted(selected),added=sorted(selected-previous),removed=sorted(previous-selected),coef=use.tolist(),base=base.tolist(),wide=wide.tolist(),**details))
            previous=selected
            if len(ids) in budgets:
                err,fail=evaluator.score(use)
                optional=set(range(6))-set(core)
                truth=set(np.flatnonzero(c[:6]!=0).tolist())
                rows.append(dict(**common,**err,failed=fail,coef=use.tolist(),truth=c.tolist(),
                    exact_support=bool(selected==truth and c[6]==0),
                    extra=sorted(selected & optional),false_terms=len(selected-truth),missing=len(truth-selected),
                    parameter_l2=float(np.linalg.norm(use-c[:6])),model_inadequate=bool(gate or details['unexplained']),
                    **details,query_s=sim_s,weak_s=weak_s,fit_s=fit_s,acquire_s=acq_s,total_s=sim_s+weak_s+fit_s+acq_s,
                    fill_distance=float(np.sqrt(planner.distance[:,ids].min(axis=1).max())),
                    information_min_eigenvalue=float(np.linalg.eigvalsh(gs.sum(0)[:6,:6])[0])))
            if len(ids)<max(budgets):
                tic=time.perf_counter()
                new,reasons=planner.select(method,ids,base,wide,use,gs,core,cfg,random,cfg['batch'])
                acq_s+=time.perf_counter()-tic
    envcost=dict(seed=seed,family=family,level=level,variant=variant,actual_solver_calls=len(env.cache),actual_solver_s=sum(v[1] for v in env.cache.values()),equivalent_calls=len(methods)*max(budgets))
    return rows,trace,envcost

def job(args):
    return run_world(*args)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['dev','dev_full','final','edge']);p.add_argument('--family',required=True)
    p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=4);p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    stage=args.stage
    seeds=(cfg['dev_seeds'] if stage.startswith('dev') else cfg['final_seeds'] if stage=='final' else list(range(54000,54004)))[args.start:args.start+args.count]
    levels=['B'] if stage=='edge' else cfg['levels']
    budgets=cfg['budgets'] if stage=='final' else [16,32] if stage.startswith('dev') else [64]
    methods=cfg['methods'] if stage!='edge' else ['sobol_wide','dopt_wide','adaptive']
    variants=[('default',96,.025)] if stage!='edge' else [('default',96,.025),('noise',96,.05),('grid',144,.025)]
    jobs=[(s,args.family,l,methods,budgets,n,sigma,v) for s in seeds for l in levels for v,n,sigma in variants]
    dest=Path('outputs')/f'{stage}_{args.family}_{args.start}';dest.mkdir(parents=True,exist_ok=False)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as ex, (dest/'metrics.jsonl').open('w') as m,(dest/'trace.jsonl').open('w') as t,(dest/'cost.jsonl').open('w') as c:
        for rows,trace,cost in ex.map(job,jobs):
            for r in rows:m.write(json.dumps(r,separators=(',',':'))+'\n')
            for r in trace:t.write(json.dumps(r,separators=(',',':'))+'\n')
            c.write(json.dumps(cost)+'\n')
            print(cost,flush=True)
if __name__=='__main__':main()
