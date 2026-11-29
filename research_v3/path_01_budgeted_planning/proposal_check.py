"""Change only the proposal center on fresh tasks to test if box sampling hid available control quality."""
import json,time
import numpy as np
from common import *
from planner import order_to_review
weights=dict(np.load('weights.npz'));cal=json.loads(Path('calibration.json').read_text())
def episode(seed,hold,method,fs):
    u,target,_=goal(seed,'burgers',hold);ac=[];ys=[];tim=[];high=low=aux=0
    rates=cal[str(hold)]['per_candidate_seconds'];B=cal[str(hold)]['unit_budgets'][1]
    for step in range(6):
        t=target[step:step+3];h=len(t);tic=time.perf_counter();center=classical(u,t,'burgers',hold,1);act=center[0].copy()
        if method!='mpc':
            rem=max(0.,B-rates['mpc']);K=8;g=stream(seed,800+step)
            N=max(1,min(256,int(rem/rates['exact']))) if method=='exact_local' else max(K,min(256,int((rem-K*rates['exact'])/(rates['cheap']+(rates['linear'] if method=='adaptive' else 0)))))
            a=np.clip(center+.25*g.normal(size=(N,h,2)),-1,1);a[0]=center
            if method=='exact_local':ids=np.arange(N)
            else:
                v=cost(rollout(u,a,'burgers',hold,'direct',fs,weights[str(fs)]),a,t,hold);low+=len(a)
                l=cost(rollout(u,a,'burgers',hold,'linear'),a,t,hold) if method=='adaptive' else None
                aux+=len(a) if l is not None else 0
                ix=order_to_review(method,v,l,K,stream(seed,400+step),cal[str(hold)]['beta'][str(fs)])
                ids=np.r_[0,[i for i in ix if i!=0]][:K].astype(int)
            vr=cost(rollout(u,a[ids],'burgers',hold,'numeric'),a[ids],t,hold);high+=len(ids);act=a[ids[vr.argmin()],0]
        tim.append(time.perf_counter()-tic);u=numeric(u[None],act[None],'burgers',hold)[0];ac.append(act);ys.append(u)
    return dict(seed=seed,hold=hold,method=method,fs=fs,ms=np.mean(tim)*1000,exact=high,cheap=low,linear_extra=aux,actions=np.array(ac).tolist(),**summarize_episode(np.array(ys),np.array(ac),target,hold,1))
if __name__=='__main__':
    with open('proposal_check.jsonl','x') as out:
        for seed in range(951000,951016):
         for hold in [1,3]:
          for m in ['mpc','exact_local','topk','adaptive']:
           for fs in ([927] if m in ['mpc','exact_local'] else [927,1631,2749]):
            out.write(json.dumps(episode(seed,hold,m,fs))+'\n')
    print('16 previously unseen goals, two segment lengths, identical classical seed plan.')
