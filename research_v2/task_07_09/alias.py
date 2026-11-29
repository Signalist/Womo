"""Post hoc observability test on new seeds. Same PDEs, frozen fit, restricted excitation family."""
import csv
import json
import numpy as np
from environment import Evaluator,physical,rng
from physics import coordinates,evolve,rel
from policy import weak,infer
cfg=json.load(open('config.json'));x=coordinates(96);rows=[]
for family in cfg['families']:
    for seed in range(56100,56108):
        true=physical(seed,family,'C');surrogate=true.copy();surrogate[2]-=surrogate[6];surrogate[6]=0.
        tests=Evaluator(true,seed)
        ds=rng(seed,101).random((32,4))
        noises=rng(seed,102).normal(0,.025,(32,13,48))
        for name in ('antiperiodic','mean_pair'):
            gs=[];gaps=[]
            for j,d in enumerate(ds):
                u=(.3+.7*d[0])*np.sin(x+2*np.pi*d[1])+(.15+.25*d[2])*np.cos(3*x+2*np.pi*d[3])
                if name=='mean_pair':u+=(-1)**j*.35
                path=evolve(u,true,np.zeros_like(x),.03,12,6)
                local=evolve(u,surrogate,np.zeros_like(x),.03,12,6)
                gaps.append(rel(local[1:],path[1:]));g,energy=weak(path[:,::2]+noises[j],.025);gs.append(g)
            base,wide,gate,details=infer(np.array(gs),energy,cfg['working'][family],cfg)
            chosen=wide if gate else base;err,fail=tests.score(chosen)
            rows.append(dict(family=family,seed=seed,design=name,mean_noiseless_pair_gap=np.mean(gaps),max_noiseless_pair_gap=max(gaps),
                             gate=gate,**details,**err,failed=fail,coef=json.dumps(chosen.tolist())))
with open('alias.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),'out-of-library observational equivalence experiments')
