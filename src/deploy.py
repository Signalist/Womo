"""Streaming end-to-end replay. Consumers receive a prespecified target compliance."""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter as now,process_time
import numpy as np
from elasticity import Mesh,oc
from study import Condition,rank_ids,retrieve,validate,Reference
from ranking import features,kernel,bank_load


def load_response():
    with np.load('data/model0.npz') as f:
        return {k:f[k] for k in ['z','response','response_mean']}


def run(c,threshold,bank,method,model):
    start=now()
    m=Mesh(16,c)
    ids=rank_ids(bank,c)
    x=None
    pre=None
    extra=0
    if method=='r0':
        i=0
        x=retrieve(m,bank['x'][ids[0]])
    else:
        xs=[retrieve(m,bank['x'][j]) for j in ids]
        if method=='response0':
            z=np.stack([features(m,xx) for xx in xs])
            scores=(kernel(z,model['z'])@model['response']+model['response_mean'])@m.force
        elif method=='linear':
            anchor=np.full(512,c.volume)
            _,g,*_=m.solve(anchor)
            scores=[g@(xx-anchor) for xx in xs]
            extra=1
        else:
            states=[m.solve(xx) for xx in xs]
            scores=[st[0] for st in states]
            extra=3
        i=int(np.argmin(scores))
        x=xs[i]
        if method=='fine_paid':
            pre=states[i]
    # Evaluate both clocks in a single trajectory. The primary time protocol
    # allows all 36 updates even when the fine-solve account would expire first.
    for k in range(36):
        state=pre if k==0 and pre is not None else m.solve(x)
        j,g,_,rho,_=state
        if j<=threshold and rho.mean()<=c.volume+1e-7 and m.connected(rho):
            vj,ok=validate(Reference(16,c),m,x)
            if not ok or vj>threshold*(1+1e-9):
                raise ValueError('solver disagreement',c.seed,method)
            wall=now()-start
            return i,True,k+extra+2,wall,vj
        if k!=35:
            x=oc(m,x,g)
    vj,_=validate(Reference(16,c),m,x)
    return i,False,37+extra,now()-start,vj


def replay():
    start,cpu=now(),process_time()
    bank=bank_load()
    model=load_response()
    methods=['r0','response0','fine_paid','linear']
    with Path('results/streaming.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['seed','method','rank','verified','charged','wall','J'])
        for path in sorted(Path('runs/test').glob('*.json')):
            r=json.loads(path.read_text())
            c=Condition.draw(r['seed'])
            for method in np.random.default_rng(c.seed+55).permutation(methods):
                i,ok,n,t,j=run(c,r['threshold'],bank,method,model)
                b=r['branch']['r'+str(i)]
                assert ok==b['hit'] and np.isclose(j,b['J_hit'],rtol=1e-7)
                w.writerow([c.seed,method,i,int(ok),n,t,j])
    Path('runs/streaming_cost.json').write_text(json.dumps(dict(wall=now()-start,cpu=process_time()-cpu)))


if __name__=='__main__':
    if len(sys.argv)==1:
        replay()
    else:
        r=json.loads(Path('runs/test/10000.json').read_text())
        tick=now()
        bank=bank_load()
        t=now()
        model=load_response() if sys.argv[1]=='response0' else None
        t2=now()
        info=run(Condition.draw(10000),r['threshold'],bank,sys.argv[1],model)
        print(json.dumps(dict(bank_s=t-tick,model_s=t2-t,online_s=info[3])))
