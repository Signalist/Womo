"""Sequential design of initial Fourier mode and observation time for a simulated PDE."""
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import qmc

cfg=json.loads(Path('config.json').read_text())
modes=cfg['candidate_modes']
grid_t=np.linspace(*cfg['time_range'],cfg['candidate_times'])
grid=np.array([(k,t) for k in range(1,modes+1) for t in grid_t])
scaled=(grid-grid.min(0))/np.ptp(grid,axis=0)
features=np.column_stack([grid[:,1],grid[:,1]*grid[:,0]**2])
model_terms=cfg.get('model_terms',2)
if model_terms==3:
    features=np.column_stack([features,grid[:,1]*grid[:,0]**4/1000])
methods=cfg.get('methods',['random','sobol','lhs','maximin','d_opt'])
def physical_power(beta):
    return cfg.get('power_by_coefficient',{}).get(str(beta),4)
clock=time.perf_counter

def fit(ids,y):
    a=features[ids]
    def residual(p):return np.exp(-a@p)-y
    def jacobian(p):return -np.exp(-a@p)[:,None]*a
    return least_squares(residual,[.4,.09,.4][:model_terms],jac=jacobian,bounds=([0,.001,0][:model_terms],[2,1,5][:model_terms])).x

def simulate(i,params,beta):
    k,t=grid[i]
    rate=params[0]+params[1]*k*k+beta*k**physical_power(beta)
    sol=solve_ivp(lambda _,u:-rate*u,(0,t),[1.],rtol=1e-8,atol=1e-10,method='DOP853')
    assert sol.success
    amplitude=sol.y[0,-1]
    assert abs(amplitude-np.exp(-t*rate))<1e-7
    return amplitude

def acquire(method,ids,p,rng,targets,n):
    available=np.ones(len(grid),bool); available[ids]=False
    if method=='d_opt':
        jac=np.exp(-features@p)[:,None]*features
        information=jac[ids].T@jac[ids]+1e-8*np.eye(model_terms)
    if method=='maximin':
        distance=np.min(((scaled[:,None]-scaled[ids])**2).sum(-1),axis=1)
    batch=[]
    for j in range(n):
        if method=='random':i=rng.choice(np.flatnonzero(available))
        elif method=='maximin':i=np.argmax(np.where(available,distance,-1))
        elif method=='d_opt':
            sensitivity=np.einsum('ij,jk,ik->i',jac,np.linalg.inv(information),jac)
            i=np.argmax(np.where(available,sensitivity,-1))
            information+=np.outer(jac[i],jac[i])
        else:
            d=((scaled-targets[len(ids)+j])**2).sum(-1)
            i=np.argmin(np.where(available,d,np.inf))
        available[i]=False
        batch.append(int(i))
        if method=='maximin':distance=np.minimum(distance,((scaled-scaled[i])**2).sum(-1))
    return batch

def run(seed,beta,method,trace):
    rng=np.random.default_rng(seed)
    params=np.array([rng.uniform(*cfg['reaction_range']),rng.uniform(*cfg['diffusion_range'])])
    # A noise draw keyed to the queried design implements common random numbers.
    # Neither these noise draws nor any simulator labels enter acquire().
    noise=rng.normal(0,cfg['sigma'],len(grid))
    test_rng=np.random.default_rng(seed+50000)
    ks=np.array([test_rng.choice(np.arange(1,13),3,replace=False) for _ in range(128)])
    wt=test_rng.normal(size=ks.shape)
    times=test_rng.uniform(*cfg['time_range'],(128,1))
    truth=wt*np.exp(-times*(params[0]+params[1]*ks**2+beta*ks**physical_power(beta)))
    ids=[]; y=[]; rows=[]
    solve_time=fit_time=acq_time=0.
    tic=clock()
    targets=None
    if method=='sobol':targets=qmc.Sobol(2,scramble=True,seed=seed).random_base2(7)
    if method=='lhs':
        targets=np.concatenate([qmc.LatinHypercube(2,seed=seed+j+100).random(cfg['batch']) for j in range(32)])
    acq_time+=clock()-tic
    start_ids=[int(np.argmin(((grid-z)**2).sum(1))) for z in cfg['initial_design']]
    assert len(set(start_ids))==4
    p=None
    while len(ids)<max(cfg['budgets']):
        tic=clock()
        selection=start_ids if not ids else acquire(method,ids,p,rng,targets,cfg['batch'])
        acq_time+=clock()-tic
        for i in selection:
            tic=clock(); value=simulate(i,params,beta)+noise[i]; solve_time+=clock()-tic
            ids.append(i); y.append(value)
            trace.writerow([seed,beta,method,len(ids),i,*grid[i],value])
        tic=clock(); p=fit(ids,np.array(y)); fit_time+=clock()-tic
        if len(ids) in cfg['budgets']:
            pred=wt*np.exp(-times*(p[0]+p[1]*ks**2+(p[2]*ks**4/1000 if model_terms==3 else 0)))
            # Parseval relative L2 across the fixed mixed-mode test population.
            nrmse=np.linalg.norm(pred-truth)/np.linalg.norm(truth)
            rows.append(dict(seed=seed,beta=beta,method=method,n=len(ids),error=nrmse,reaction=p[0],diffusion=p[1],true_reaction=params[0],true_diffusion=params[1],query_s=solve_time,fit_s=fit_time,acquire_s=acq_time,total_s=solve_time+fit_time+acq_time))
    return rows

def main():
    rows=[]
    with open('queries.csv','w') as f:
        trace=csv.writer(f);trace.writerow(['seed','beta','policy','query','candidate_id','k','t','observed'])
        for rep in range(cfg['seeds']):
            # Rotate execution order for the time comparison.
            for beta in cfg['unmodeled_biharmonic']:
                for name in np.roll(methods,rep):
                    rows.extend(run(cfg['seed']+rep,beta,str(name),trace))
    with open('rows.csv','w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    summary=[]
    for beta in cfg['unmodeled_biharmonic']:
        for n in cfg['budgets']:
            def data(method,key):
                return np.array([r[key] for r in rows if r['method']==method and r['beta']==beta and r['n']==n])
            for name in methods:
                err=data(name,'error');diff=err-data('sobol','error')
                rng=np.random.default_rng(cfg['bootstrap_seed'])
                ci=np.quantile(rng.choice(diff,(4000,len(diff))).mean(1),[.025,.975])
                summary.append(dict(beta=beta,n=n,method=name,mean_error=err.mean(),diff_vs_sobol_mean=diff.mean(),paired_bootstrap95=ci.tolist(),**{k:float(np.median(data(name,k))) for k in ['total_s','query_s','fit_s','acquire_s']}))
    Path('result.json').write_text(json.dumps(summary,indent=2)+'\n')
    for r in summary:print(r)
if __name__=='__main__':main()
