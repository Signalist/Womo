import argparse,json,time
import pandas as pd,numpy as np
from common import *
from planner import make_plan,order_to_review
cfg=json.loads(Path('config.json').read_text());cal=json.loads(Path('calibration.json').read_text());weights=dict(np.load('weights.npz'))
def pool_test(seed,hold,fs):
    u,t,_=goal(seed,'burgers',hold);a=bank(seed,0,64,3)
    v,l,ref=[cost(rollout(u,a,'burgers',hold,m,fs,weights[str(fs)]),a,t[:3],hold) for m in ('direct','linear','numeric')]
    rows=[]
    for tier,(N,K) in enumerate(zip(cfg['bank_N'],cfg['review_K'])):
        vv=v[:N];ll=l[:N];r=ref[:N];rate=cal[str(hold)]['per_candidate_seconds'];B=cal[str(hold)]['unit_budgets'][tier]
        for method in ['cheap','exact','topk','random_review','adaptive','no_disagreement']:
            if method=='cheap':ids=np.argsort(vv)[:K];chosen=ids[0];calls=0
            elif method=='exact':
                ids=np.arange(max(1,min(N,int(B/rate['exact']))));chosen=ids[r[ids].argmin()];calls=len(ids)
            else:
                ids=order_to_review(method,vv,ll,K,stream(seed,550),cal[str(hold)]['beta'][str(fs)]);chosen=ids[r[ids].argmin()];calls=len(ids)
            elite=np.argsort(r)[:K];rows.append(dict(seed=seed,hold=hold,fs=fs,tier=tier,method=method,N=N,K=K,chosen=int(chosen),regret=float(r[chosen]-r.min()),miss=int(chosen!=r.argmin()),recall=len(set(ids)&set(elite))/K,elite_regret=float(np.mean(np.sort(r[ids])[:min(len(ids),K)])-np.sort(r)[:min(len(ids),K)].mean()),exact=calls))
    return rows
def episode(seed,hold,fs,tier,method,mode):
    u,t,witness=goal(seed,'burgers',hold);v=u.copy();warm=np.zeros((3,2));ys=[];ac=[];records=[];plant=0.
    for j in range(6):
        target=t[j:j+3];plan,stats=make_plan(v,target,hold,method,fs,weights[str(fs)],tier,mode,seed,j,warm[:len(target)],cal[str(hold)])
        warm.fill(0);warm[:len(plan)-1]=plan[1:]
        tic=time.perf_counter();v=numeric(v[None],plan[:1],'burgers',hold)[0];plant+=time.perf_counter()-tic
        ac.append(plan[0]);ys.append(v);records.append(stats)
    return dict(seed=seed,hold=hold,fs=fs,tier=tier,method=method,mode=mode,plant_s=plant,actions=np.array(ac).tolist(),steps=records,**summarize_episode(np.array(ys),np.array(ac),t,hold,1))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['devpool','testpool','work','wall']);ap.add_argument('--start',type=int,default=0);ap.add_argument('--count',type=int,default=20);args=ap.parse_args()
    stage=args.stage;start=cfg['dev_first'] if stage=='devpool' else cfg['test_first'];seeds=range(start+args.start,start+args.start+(6 if stage=='devpool' else args.count))
    if stage.endswith('pool'):
        rows=[r for s in seeds for hold in cfg['holds'] for fs in cfg['feature_seeds'] for r in pool_test(s,hold,fs)]
        pd.DataFrame(rows).to_csv(stage+'.csv',index=False);print(pd.DataFrame(rows).groupby('method').regret.mean());return
    # Common single-thread warmup per model, scenario and feature readout.
    for hold in cfg['holds']:
        u,t,_=goal(811000,'burgers',hold)
        for fs in cfg['feature_seeds']:
            for m in cfg['methods']:make_plan(u,t[:3],hold,m,fs,weights[str(fs)],0,'work',811000,0,np.zeros((3,2)),cal[str(hold)])
    with open(f'{stage}_{args.start}.jsonl','x') as out:
        for s in seeds:
         for hold in cfg['holds']:
          for tier in [0,1]:
           for m in np.roll(cfg['methods'],s%len(cfg['methods'])):
            for fs in (cfg['feature_seeds'] if m not in ('mpc','linear','exact') else [927]):
                r=episode(s,hold,fs,tier,str(m),stage);out.write(json.dumps(r)+'\n')
         print(s,flush=True)
if __name__=='__main__':main()
