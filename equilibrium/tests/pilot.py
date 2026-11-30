from pathlib import Path
import json
import time
import numpy as np
from physical import Elastic,task
from synthesis import bank,neighbours,density_interp,synthesize
from elasticity import volume_fit

def main():
    start=time.perf_counter()
    cpu=time.process_time()
    s=Elastic(16)
    data=bank(s,range(61000,61036),55)
    np.savez('equilibrium/data/dev_bank.npz',**data)
    bank_s=time.perf_counter()-start
    rows=[]
    for seed in range(62000,62012):
        Z=task(seed,1 if seed%2==0 else 2)
        uni=np.full(s.n,s.volume)
        _,_,_,ref,_=s.path(Z,uni,90)
        methods={'uniform':uni,'nearest':data['x'][neighbours(data,Z,1)[0]],'interp':density_interp(s,data,Z)}
        t=time.perf_counter()
        x,q,ub=synthesize(s,data,Z)
        sec=time.perf_counter()-t
        j=s.solve(x,Z)[0]
        bal=s.balance_error(q,Z)
        assert bal<1e-6 and ub[-1]>=j*(1-1e-7) and np.max(np.diff(ub))<=1e-5, (bal,ub,j)
        methods['dual']=x
        metrics={}
        for n,x in methods.items():
            _,_,_,js,wall=s.path(Z,x,36)
            metrics[n]=dict(js=js.tolist(),wall=wall)
        rows.append(dict(seed=seed,rank=Z.shape[1],reference=ref[-1],methods=metrics,
                         bound=ub.tolist(),initial_true=j,balance=bal,dual_s=sec))
    out=dict(rows=rows,bank_s=bank_s,wall=time.perf_counter()-start,cpu=time.process_time()-cpu,
             factorizations=s.factorizations,rhs=s.right_sides)
    Path('equilibrium/results/pilot.json').write_text(json.dumps(out,indent=1))
    for rank in [1,2]:
        sel=[r for r in rows if r['rank']==rank]
        for n in methods:
            paths=np.array([r['methods'][n]['js'] for r in sel])
            ref=np.array([r['reference'] for r in sel])
            got=paths/ref[:,None]
            steps=np.where(np.any(got<=1.05,axis=1),np.argmax(got<=1.05,axis=1)+1,36)
            print(rank,n,'relative J at 0/5/12/35',np.round(np.median(got[:,[0,5,12,35]],axis=0),3),'steps',steps.mean())
        print('bound/actual',np.median([r['bound'][-1]/r['initial_true'] for r in sel]),'dual_ms',1000*np.mean([r['dual_s'] for r in sel]))
    print('wall',out['wall'])
if __name__=='__main__':
    main()
