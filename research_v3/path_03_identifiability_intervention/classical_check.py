"""Check the single-design T approximation against cumulative T and Bayesian structure information gain."""
import csv,gzip,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.special import logsumexp
import experiment as ex
def classical(method,ids,pr,forecast,geom,price,noise,family,kref,g):
    mass=np.maximum(pr.sum(1),1e-300);cond=pr/np.maximum(mass[:,None],1e-300)
    for j in range(2):
        if cond[j].sum()<.99:cond[j]=1/len(cond[j])
    if method=='cumulative_T':
        dist=np.sum((forecast[:,0,:,None]-forecast[:,1,None,:])**2,axis=-1)
        cumulative=dist[ids].sum(0);total=cumulative+dist
        s=mass[0]*(total.min(2)@cond[0])+mass[1]*(total.min(1)@cond[1])
    else:
        s=np.zeros(len(geom));z=g.normal(size=(8,15));perturb=np.concatenate([z,-z])*noise
        for m in range(2):
            # Stratified conditional particles plus antithetic Gaussian draws; common draws across designs.
            particle=np.minimum((np.cumsum(cond[m])[:,None]<(np.arange(16)+.5)/16).sum(0),len(cond[m])-1)
            y=forecast[:,m,particle]+perturb
            likes=[]
            for j in range(2):
                pred=forecast[:,j]
                norm=np.sum(y*y,axis=2)[:,:,None]+np.sum(pred*pred,axis=2)[:,None,:]-2*(y@pred.swapaxes(1,2))
                likes.append(logsumexp(-norm/(2*noise**2)+np.log(np.maximum(cond[j],1e-300)),axis=2))
            mix=np.logaddexp(likes[0]+np.log(mass[0]),likes[1]+np.log(mass[1]))
            s+=mass[m]*np.mean(likes[m]-mix,axis=1)
        s/=price
    s[ids]=-np.inf;i=int(s.argmax());return i,float(s[i])
def run(args):
    s,f=args;ex.cfg['methods']=['cumulative_T','model_EIG_cost'];ex.choose=classical
    return ex.work((s,f,'test','default'))
if __name__=='__main__':
    rows=[];cost=[]
    with ProcessPoolExecutor(5) as pool,gzip.open('classical_trace.jsonl.gz','xt') as t:
        for r,tr,c in pool.map(run,[(s,f) for s in range(953000,953016) for f in ex.cfg['families']]):
            rows+=r;cost.append(c)
            for z in tr:t.write(json.dumps(z,separators=(',',':'))+'\n')
    d=pd.DataFrame(rows);d.to_csv('classical_check.csv',index=False);pd.DataFrame(cost).to_csv('classical_cost.csv',index=False)
    print(d.query('q==4').groupby(['method','family']).correct.mean())
