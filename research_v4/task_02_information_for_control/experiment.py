import argparse
import csv
import gzip
import json
from time import perf_counter
import numpy as np
from scipy.stats import chi2
from physics import coordinates, evolve, initial
from policy import (cfg, DT, NODES, RATES, PRIOR, SIGMA, PENALTY, transition, plan,
                    follow, action, update)

WEIGHTS=np.array(cfg['weights'])
THRESHOLD=chi2.ppf(.99,np.arange(1,7))
METHODS=cfg['methods']+['hedge','robust_feedback','dual_blind_first','prior_ce']

def draw(seed,group,stage):
    def rng(k):return np.random.default_rng(np.random.SeedSequence([seed,k]))
    # Distinct streams for target, initial field, mechanism, parameter and noise.
    g=rng(1)
    u=initial(g.random(6),64)
    u+=g.uniform(-.035,.035)-u.mean()
    g=rng(2)
    amp=g.choice([-1.,1.])*g.uniform(*((.008,.035) if group=='A' else (.31,.53)))
    schedule=([.15,.4,.7,1.,1.,1.] if stage!='transfer' else [0.,-.2,.2,.65,.95,1.])
    targets=amp*np.array(schedule)
    j=int(rng(3).integers(2));theta=rng(4).uniform(*cfg['theta_range'])
    gain=.55 if stage=='outside' else 1.
    return u,targets,j,theta,gain,rng(5).normal(0,SIGMA,6)

def episode(seed,group,stage,method):
    u,target,j,theta,gain,noise=draw(seed,group,stage)
    coeff=np.array([.06,-1.,-j*theta,0.,0.,0.,(1-j)*theta])
    rate=j*theta
    means=np.full(len(RATES),u.mean())
    logw=np.log(PRIOR);ss=np.zeros_like(logw)
    initial_field=u.tolist()
    trace=[];costs=[];energies=[];errors=[];probes=0;misses=0;failures=0
    bank_t=perf_counter()
    factors=np.array([transition(r,1.) for r in RATES])
    bank=perf_counter()-bank_t
    elapsed=0.;plant_s=0.;update_s=0.;peak=0.;max_error=0.
    oracle_state=u.mean()
    for k in range(6):
        tick=perf_counter()
        # Only reference F receives the hidden coefficients.
        private=(oracle_state,rate,gain) if method=='oracle' else None
        planning_states=means
        planning_logw=logw
        planning_method='dual' if method=='dual_blind_first' else method
        if method=='prior_ce':
            planning_method='passive'
            planning_logw=np.log(PRIOR)
        if method=='robust_feedback':
            planning_method='robust'
            planning_states=np.full_like(means,trace[-1]['observed']) if k else means
        a,probe,reason,scores,ok=action(planning_method,planning_states,planning_logw,target[k:],WEIGHTS[k:],k==0,private)
        failures+=int(not ok)
        duration=perf_counter()-tick
        peak=max(peak,duration)
        if duration>cfg['seconds_per_decision'] or not ok:
            a=0.;probe=False;reason='zero fallback after deadline or solver failure';misses+=1
        assert np.isfinite(a) and abs(a)<=1.+1e-10
        pre=means.copy();prior=np.exp(logw);m=u.mean()
        tick=perf_counter()
        u=evolve(u,coeff,np.full(len(u),gain*a),DT,1,64)[-1]
        plant_s+=perf_counter()-tick
        new=u.mean();measured=new+noise[k]
        d,b=transition(rate,gain);oracle_state=d*oracle_state+b*a
        max_error=max(max_error,abs(oracle_state-new))
        assert np.isfinite(u).all() and max_error<1e-8
        tick=perf_counter()
        means=factors[:,0]*means+factors[:,1]*a
        updated,err=update(logw,means,measured)
        if method!='dual_blind_first' or k:
            logw=updated
        ss+=err
        delta=perf_counter()-tick;elapsed+=duration+delta;update_s+=delta
        post=np.exp(logw)
        err=new-target[k];loss=WEIGHTS[k]*err**2+PENALTY*a*a
        costs.append(loss);energies.append(DT*a*a);errors.append(err)
        probes+=int(probe)
        trace.append(dict(k=k,prior_states=pre.tolist(),before=prior.tolist(),reason=reason,choices=scores,
                          action=a,probe=bool(probe),prior_observation=m if k==0 else trace[-1]['observed'],
                          observed=measured,after=post.tolist(),prediction=means.tolist(),
                          energy=DT*a*a,step_cost=loss,remaining_time=(5-k)*DT,
                          min_residual=ss.min(),alarm=bool(ss.min()>THRESHOLD[k]),plan_ms=duration*1000))
    mass0=np.exp(logw[0]);pred=int(mass0<.5)
    theta_est=np.exp(logw[1:]-np.logaddexp.reduce(logw[1:]))@NODES
    base=dict(seed=seed,group=group,stage=stage,method=method,true_j=j,theta=theta,gain=gain)
    row=dict(**base,J=sum(costs),post_probe_J=sum(costs[1:]),first_J=costs[0],
             success=int(abs(errors[-1])<=.08 and np.mean(np.square(errors))<=.012),
             energy=sum(energies),probe_energy=energies[0] if trace[0]['probe'] else 0.,
             probe_time=DT*probes,total_time=DT*6,probes=probes,
             correct=int(pred==j and stage!='outside'),unique=int(max(mass0,1-mass0)>=.95),
             p0=mass0,first_p0=trace[0]['after'][0],theta_err=abs(theta_est-theta) if j else '',
             alarm=trace[-1]['alarm'],deadline_fallbacks=misses,solver_failures=failures,
             terminal_error=abs(errors[-1]),plan_update_ms=elapsed*1000,peak_decision_ms=peak*1000,
             bank_ms=bank*1000,update_ms=update_s*1000,plant_ms=plant_s*1000,mean_law_error=max_error)
    return row,dict(**base,target=target.tolist(),initial=initial_field,trace=trace,result=row)

def verify_dev():
    # Oracle action disagreement and transfer loss from using the other law's entire plan.
    rows=[]
    for s in range(*[cfg['dev'][0],sum(cfg['dev'])]):
        for group in ['A','B']:
            u,t,_,theta,_,_=draw(s,group,'dev')
            x=u.mean()
            for rate,other in [(0.,theta),(theta,0.)]:
                a=plan(x,rate,1.,t,WEIGHTS);b=plan(x,other,1.,t,WEIGHTS)
                from scipy.optimize import lsq_linear
                d,g=transition(rate,1.)
                G=np.array([[g*d**(i-j) if i>=j else 0. for j in range(6)] for i in range(6)])
                M=np.vstack((np.sqrt(WEIGHTS)[:,None]*G,np.sqrt(PENALTY)*np.eye(6)))
                rhs=np.r_[np.sqrt(WEIGHTS)*(t-x*d**np.arange(1,7)),np.zeros(6)]
                ref=lsq_linear(M,rhs,bounds=(-1,1),tol=1e-12).x
                np.testing.assert_allclose(a,ref,atol=1e-6)
                rows.append(dict(seed=s,group=group,rate=rate,delta_action=np.linalg.norm(b-a),
                    transfer_loss=follow(x,rate,1.,b,t,WEIGHTS)-follow(x,rate,1.,a,t,WEIGHTS),
                    terminal=abs(d**6*x+G[-1]@a-t[-1]),reference_max_delta=max(abs(ref-a))))
    with open('development_cross_control.csv','x') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');stage=p.parse_args().stage
    if stage=='dev':verify_dev()
    # Build all signatures before timed decisions, with a disjoint training-free pilot.
    for m in METHODS:
        tic=perf_counter();episode(709001,'B','dev',m);print('cold episode',m,perf_counter()-tic)
    first,count=cfg[stage]
    with open(stage+'.csv','x') as f,gzip.open(stage+'_trace.jsonl.gz','xt') as tf:
        writer=None
        for s in range(first,first+count):
            for group in ['A','B']:
                for m in np.roll(METHODS,s%len(METHODS)):
                    row,detail=episode(s,group,stage,str(m))
                    if writer is None:writer=csv.DictWriter(f,row);writer.writeheader()
                    writer.writerow(row);tf.write(json.dumps(detail,separators=(',',':'))+'\n')
    print('completed',stage,count)

