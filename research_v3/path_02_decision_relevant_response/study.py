"""Goal-independent physics models and a direct goal-dependent cost head in the same receding-horizon search."""
import argparse,json,time
from itertools import product
import numpy as np,pandas as pd
from common import *
from value import values
cfg=json.loads((p2/'config.json').read_text())
w=dict(np.load(p2/'weights.npz'))
def score(m,u,a,t,f,hold,fs,term,path=False):
    if m=='value':return values(u,a,t,hold,term,w[f'{f}_{hold}_{fs}_value'],fs)
    y=rollout(u,a,f,hold,'numeric' if m=='numeric' else 'linear' if m=='mpc' else 'segment_'+m,fs,w.get(f'{f}_{hold}_{fs}_{m}'))
    return y if path else cost(y,a,t,hold,term)
def calibrate():
    out={}
    for f,hold in product(cfg['families'],cfg['holds']):
        d={}
        for m in cfg['methods']:
            ts=[]
            for seed in range(cfg['dev_first'],cfg['dev_first']+4):
                u,t,_=goal(seed,f,hold);a=bank(seed,0,24,3)
                for j in range(3):
                    tic=time.perf_counter()
                    if m=='mpc':classical(u,t[:3],f,hold,1)
                    else:score(m,u,a,t[:3],f,hold,927,1)
                    if j:ts.append(time.perf_counter()-tic)
            d[m]=float(np.median(ts))/(1 if m=='mpc' else 24)
        out[f'{f}_{hold}']=dict(rates=d,soft_seconds=max(.003,1.8*d['paired']*cfg['N']+.0008))
    save(p2/'calibration.json',out);print(out)
def offline(seed,f,hold,term):
    u,t,_=goal(seed,f,hold);t=t[:3];a=bank(seed,0,cfg['N'],3);subset=a[:8]
    # Physical finite differences use a central action perturbation with a fixed public direction.
    d=stream(seed,26).normal(size=subset.shape);d/=np.linalg.norm(d,axis=(1,2),keepdims=True)
    plus=np.clip(subset+.02*d,-1,1);minus=np.clip(subset-.02*d,-1,1)
    test=np.concatenate([subset,subset*[1,0],subset*[0,1],np.zeros_like(subset)])
    def parts(z):
        both,one,two,zero=np.split(z,4);return both-zero,both-one-two+zero
    ref=score('numeric',u,a,t,f,hold,927,term)
    truth=score('numeric',u,test,t,f,hold,927,term,True);r0,i0=parts(truth)
    def derivative(m,fs):
        v=score(m,u,np.concatenate([plus,minus]),t,f,hold,fs,term)
        p,n0=np.split(v,2);return (p-n0)/.04
    sens=derivative('numeric',927);rows=[]
    for m in cfg['methods']:
     for fs in (cfg['features'] if m not in ('numeric','mpc','value') else [927]):
        v=score(m,u,a,t,f,hold,fs,term);extra={}
        if m!='value':
            p=score(m,u,test,t,f,hold,fs,term,True);r,i=parts(p)
            extra=dict(field=np.linalg.norm(p[:8]-truth[:8])/np.linalg.norm(truth[:8]),response=np.linalg.norm(r-r0)/np.linalg.norm(r0),interaction=np.linalg.norm(i-i0)/max(1e-12,np.linalg.norm(i0)))
        rows.append(dict(seed=seed,family=f,hold=hold,term=term,fs=fs,method=m,sensitivity_rel=np.linalg.norm(derivative(m,fs)-sens)/max(1e-10,np.linalg.norm(sens)),inter_rms=np.sqrt(np.mean(i0*i0)),sens_rms=np.sqrt(np.mean(sens*sens)),top_miss=int(v.argmin()!=ref.argmin()),**extra,**rank_stats(v,ref)))
    return rows
def episode(seed,f,hold,term,fs,m,mode,cal):
    u,target,_=goal(seed,f,hold);warm=np.zeros((3,2));steps=[];ys=[];acts=[];plant=0.
    for j in range(6):
        t=target[j:j+3];h=len(t);tic=time.perf_counter();limit=cal['soft_seconds'] if mode=='wall' else np.inf;deadline=tic+limit
        best=warm[:h].copy();seen=late=accepted=0;vbest=np.inf
        if m=='mpc':
            plan=classical(u,t,f,hold,term);seen=1+2*h
            if time.perf_counter()<=deadline:best=plan;accepted=1
            else:late=1
        else:
            a=bank(seed,j,512,h,warm[:h]);cap=512 if mode=='wall' else cfg['N'];batch=8 if mode=='wall' else cap
            for i in range(0,cap,batch):
                if time.perf_counter()+.80*batch*cal['rates'][m]*h/3>=deadline:break
                part=a[i:i+batch];v=score(m,u,part,t,f,hold,fs,term);seen+=len(v);idx=int(v.argmin())
                if time.perf_counter()>deadline:late+=len(v);break
                accepted+=len(v)
                if np.isfinite(v[idx]) and v[idx]<vbest:best=part[idx].copy();vbest=float(v[idx])
        elapsed=time.perf_counter()-tic;steps.append(dict(ms=1000*elapsed,over=int(elapsed>limit),late=late,fallback=int(not accepted),evaluated=seen,exact=seen if m=='numeric' else 0,transitions=h*seen))
        warm.fill(0);warm[:h-1]=best[1:];tic=time.perf_counter();u=numeric(u[None],best[:1],f,hold)[0];plant+=time.perf_counter()-tic
        ys.append(u);acts.append(best[0])
    return dict(seed=seed,family=f,hold=hold,term=term,fs=fs,method=m,mode=mode,steps=steps,actions=np.array(acts).tolist(),plant_s=plant,**summarize_episode(np.array(ys),np.array(acts),target,hold,term))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['calibrate','dev','offline','work','wall']);ap.add_argument('--start',type=int,default=0);ap.add_argument('--count',type=int,default=16);args=ap.parse_args()
    stage=args.stage
    if stage=='calibrate':calibrate();return
    first=cfg['dev_first'] if stage=='dev' else cfg['test_first'];seeds=range(first+args.start,first+args.start+(4 if stage=='dev' else args.count))
    if stage in ('dev','offline'):
        rows=[r for s,f,hold,term in product(seeds,cfg['families'],cfg['holds'],[1.] if stage=='dev' else cfg['terminal_test']) for r in offline(s,f,hold,term)]
        d=pd.DataFrame(rows);d.to_csv(stage+'.csv',index=False);print(d.groupby('method')[['regret','sensitivity_rel']].mean());return
    cal=json.loads((p2/'calibration.json').read_text())
    for f,hold in product(cfg['families'],cfg['holds']):
        u,t,_=goal(cfg['dev_first'],f,hold)
        for m in cfg['methods']:
            if m=='mpc':classical(u,t[:3],f,hold,1)
            else:score(m,u,bank(42,0,16,3),t[:3],f,hold,927,1)
    with open(f'{stage}_{args.start}.jsonl','x') as out:
        for s in seeds:
         for f,hold,term in product(cfg['families'],cfg['holds'],cfg['terminal_test']):
          for m in np.roll(cfg['methods'],s%len(cfg['methods'])):
           for fs in (cfg['features'] if m not in ('numeric','mpc','value') else [927]):
                r=episode(s,f,hold,term,fs,str(m),stage,cal[f'{f}_{hold}']);out.write(json.dumps(r)+'\n')
         print(s,flush=True)
if __name__=='__main__':main()
