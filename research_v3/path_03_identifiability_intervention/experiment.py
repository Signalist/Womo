import argparse,csv,gzip,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from common import coordinates,initial,stream
from physics import evolve
from design import choose,posterior
cfg=json.loads(Path('config.json').read_text());ns=cfg['particles']
def coeff(fam,kref,j,theta,outside=False):
    c=np.zeros(7);c[0]=.06
    if fam=='linear':
        if j==0:c[0]+=theta/kref**2
        else:c[2]-=theta
    else:
        if fam=='burgers':c[1]=-1.
        else:c[2:4]=[.85,-.85]
        if j==0:c[6]=theta
        else:c[2]-=theta
        if outside:c[5]=.50
    return c
def field(u,c,T,force=0.,linear=False):
    x=coordinates(len(u));f=force*(.45+np.cos(2*x+.3))
    if linear:
        k=np.arange(len(u)//2+1);r=c[2]-c[0]*k*k
        gain=np.full_like(r,T);np.divide(np.expm1(T*r),r,out=gain,where=abs(r)>1e-14)
        return np.fft.irfft(np.exp(T*r)*np.fft.rfft(u)+gain*np.fft.rfft(f),n=len(u))
    return evolve(u,c,f,T,1,max(8,int(np.ceil(T/(.004 if len(u)<=96 else .002)))))[-1]
def measure(v):
    z=np.fft.rfft(v)/len(v);return np.r_[z[0].real,2*z[1:8].real,2*z[1:8].imag]
def make_u(row,phase,n):
    offset,k,amp,T,change=row;x=coordinates(n)
    return offset+amp*np.sin(k*x+phase)+change*.30*np.cos((k+2)*x-.5*phase)
def work(args):
    seed,fam,stage,variant=args;g=stream(seed,11)
    kref=1 if stage=='dev' else int(g.choice([2,3]))
    true_j=int((seed+int(fam=='allen'))%2);theta=g.uniform(.17,.53)
    prior=(.10,.60) if variant=='prior' else tuple(cfg['prior']);nodes=np.linspace(*prior,ns)
    sigma=cfg['sigma'];assumed=sigma*(1.6 if variant=='noise_model' else 1.)
    if variant=='more_noise':sigma*=1.6;assumed=sigma
    obsgrid=144 if variant=='grid' else 96
    # First 33 candidates preserve the exact ambiguity; distinct phases and times yield distinct full experiments.
    geom=[];phase=g.uniform(-np.pi,np.pi,72)
    for i in range(len(phase)):
        neutral=i<33;k=kref if neutral else int(g.integers(1,5))
        off=0. if neutral else g.uniform(-.48,.48)
        geom.append([off,k,g.uniform(.35,.79),g.uniform(.14,.38),int(not neutral)])
    geom=np.array(geom);price=1.+abs(geom[:,0])+geom[:,3]+.2*geom[:,4]
    c=coeff(fam,kref,true_j,theta,variant=='outside')
    tic=time.perf_counter();forecast=np.empty((len(geom),2,ns,15))
    for i,row in enumerate(geom):
        u=make_u(row,phase[i],48)
        for j in (0,1):
            for l,value in enumerate(nodes):forecast[i,j,l]=measure(field(u,coeff(fam,kref,j,value),row[3],linear=fam=='linear'))
    predictions_s=time.perf_counter()-tic
    # Held tests have independent ICs and a force with DC and a new spatial phase.
    bank=[];truth=[]
    for d in stream(seed,52).random((2,6)):
      for force in [0.,.45]:
        uv=initial(d,96);truth.append(field(uv,c,.65,force,fam=='linear')[::2])
        bank.append([[field(uv[::2],coeff(fam,kref,j,z),.65,force,fam=='linear') for z in nodes] for j in (0,1)])
    bank=np.array(bank);truth=np.array(truth)
    cache={};rows=[];trace=[]
    for method in cfg['methods']:
        logw=np.zeros((2,ns));ids=[];errors=np.zeros_like(logw);total=0.;cpu=0.;g=stream(seed,70)
        for it in range(1,33):
            pr=posterior(logw);tic=time.perf_counter()
            i,score=(0,0.) if not ids else choose(method,ids,pr,forecast,geom,price,assumed,fam,kref,g)
            cpu+=time.perf_counter()-tic
            if i not in cache:
                u=make_u(geom[i],phase[i],obsgrid)
                cache[i]=measure(field(u,c,geom[i,3],linear=fam=='linear'))+stream(seed,1000+i).normal(0,sigma,15)
            y=cache[i];last=pr.sum(1);ids.append(i);total+=price[i]
            d2=np.sum((forecast[i]-y)**2,axis=-1)/assumed**2
            errors+=d2;logw-=d2/2;pr=posterior(logw);mass=pr.sum(1)
            best=int(mass.argmax());reject=bool(errors.min()/(15*it)>cfg['reject_chi2'])
            unique=bool(mass[best]>=cfg['unique_probability'] and not reject)
            est=np.einsum('jk,bjkn->bn',pr,bank);er=np.linalg.norm(est-truth,axis=1)/np.maximum(1e-12,np.linalg.norm(truth,axis=1))
            cond=np.exp(logw-np.max(logw,axis=1,keepdims=True));cond/=cond.sum(1,keepdims=True)
            means=cond@nodes;sd=np.sqrt(np.sum(cond*(nodes-means[:,None])**2,axis=1))
            rec=dict(seed=seed,family=fam,variant=variant,method=method,q=it,id=i,kref=kref,true_model=true_j,true_theta=theta,cumulative_cost=total,changed=bool(geom[i,4]),correct=int(unique and best==true_j and variant!='outside'),wrong=int(unique and (best!=true_j or variant=='outside')),reject=int(reject),unique=int(unique),prob_true=float(mass[true_j]),free=float(er[::2].mean()),forced=float(er[1::2].mean()),select_s=cpu)
            if it in cfg['budgets']:rows.append(rec)
            trace.append(dict(**rec,design=geom[i].tolist(),phase=phase[i],before=last.tolist(),after=mass.tolist(),theta_mean=means.tolist(),theta_sd=sd.tolist(),score=score,observed=y.tolist(),chi2=float(errors.min()/(15*it))))
    return rows,trace,dict(seed=seed,family=fam,variant=variant,prediction_bank_s=predictions_s,actual_queries=len(cache),protocol_queries=32*len(cfg['methods']))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['dev','test','edge']);args=ap.parse_args();stage=args.stage
    start,count=cfg[stage];families=cfg['dev_families'] if stage=='dev' else cfg['families']
    jobs=[(s,f,stage,v) for s in range(start,start+count) for f in families for v in (['default','prior','noise_model','more_noise','grid']+(['outside'] if f!='linear' else []) if stage=='edge' else ['default'])]
    with ProcessPoolExecutor(6) as ex,open(stage+'.csv','x') as m,gzip.open(stage+'_trace.jsonl.gz','xt') as t,open(stage+'_cost.csv','x') as c:
        wm=wc=None
        for rows,trace,co in ex.map(work,jobs):
            if wm is None:
                wm=csv.DictWriter(m,rows[0]);wm.writeheader();wc=csv.DictWriter(c,co);wc.writeheader()
            wm.writerows(rows);wc.writerow(co)
            for r in trace:t.write(json.dumps(r,separators=(',',':'))+'\n')
            print(co,flush=True)
if __name__=='__main__':main()
