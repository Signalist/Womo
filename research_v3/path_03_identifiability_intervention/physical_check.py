"""Predeclared explanatory follow-up. No trained coefficients or changes to the frozen study."""
import csv,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
import experiment as ex
from design import choose as standard,posterior
cfg=ex.cfg
def physical_or_standard(method,ids,pr,forecast,geom,price,noise,family,kref,g):
    if method!='leverage_hand':return standard(method,ids,pr,forecast,geom,price,noise,family,kref,g)
    m,k,a,t,change=geom.T
    if family=='linear':
        amp=abs(m)+a*abs(k*k/kref**2-1)*np.exp(-.06*k*k*t)+.30*change*abs((k+2)**2/kref**2-1)*np.exp(-.06*(k+2)**2*t)
    else:amp=np.maximum(0,(-1)**len(ids)*m)
    score=(amp*t)**2/price;score[ids]=-np.inf
    i=int(np.argmax(score));return i,float(score[i])
def extra(args):
    seed,f=args
    ex.choose=physical_or_standard;cfg['methods']=['adaptive','physical','leverage_hand','topt']
    rows,trace,expense=ex.work((seed,f,'test','default'))
    # Second control: literal same waveform, independent noise at increasing observation times.
    g=ex.stream(seed,11);k0=int(g.choice([2,3]));theta=g.uniform(.17,.53);j=(seed+int(f=='allen'))%2
    logw=np.zeros((2,cfg['particles']));nodes=np.linspace(*cfg['prior'],cfg['particles']);time_rows=[]
    for q,T in enumerate(np.linspace(.12,.38,32),1):
        row=[0,k0,.60,T,0];u=ex.make_u(row,.37,96);c=ex.coeff(f,k0,j,theta)
        y=ex.measure(ex.field(u,c,T,linear=f=='linear'))+ex.stream(seed,2000+q).normal(0,cfg['sigma'],15)
        u=ex.make_u(row,.37,48)
        pred=np.array([[ex.measure(ex.field(u,ex.coeff(f,k0,id,z),T,linear=f=='linear')) for z in nodes] for id in (0,1)])
        gap=float(np.max(abs(pred[1]-pred[0])));logw-=np.sum((pred-y)**2,axis=-1)/(2*cfg['sigma']**2)
        pr=posterior(logw);time_rows.append(dict(seed=seed,family=f,q=q,T=T,k=k0,amplitude=.60,phase=.37,offset=0,p_model0=pr[0].sum(),max_model_gap=gap,unique=int(pr.sum(1).max()>=.95),observed=json.dumps(y.tolist())))
    return rows,time_rows,expense,trace
if __name__=='__main__':
    import gzip
    rows=[];times=[];cost=[]
    with ProcessPoolExecutor(5) as pool,gzip.open('physical_check_trace.jsonl.gz','xt') as f:
        for r,t,c,trace in pool.map(extra,[(s,f) for s in range(953000,953016) for f in cfg['families']]):
            rows+=r;times+=t;cost.append(c)
            for z in trace:f.write(json.dumps(z,separators=(',',':'))+'\n')
    pd.DataFrame(rows).to_csv('physical_check.csv',index=False);pd.DataFrame(times).to_csv('time_only_fixed.csv',index=False);pd.DataFrame(cost).to_csv('physical_check_cost.csv',index=False)
    print(pd.DataFrame(rows).query('q==4').groupby(['method','family']).correct.mean().unstack());print('largest fixed-waveform structural probability',max(abs(r['p_model0']-.5) for r in times)+.5)
