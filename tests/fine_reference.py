"""Obtain an independently verified fine-grid reference for each frozen problem."""
import csv,json
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from elasticity import Mesh,Condition,oc
from reference import Reference

def main():
    start,cpu=perf_counter(),process_time()
    with Path('results/fine_reference.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['seed','best_J','independent_J','iter','active_feasible','wall'])
        for seed in range(10000,10128):
            tick=perf_counter()
            c=Condition.draw(seed)
            m=Mesh(32,c)
            x=np.full(2048,c.volume)
            best=np.inf
            chosen=None
            for it in range(90):
                j,g,_,rho,_=m.solve(x)
                if j<best and rho.mean()<=c.volume+1e-7 and m.connected(rho):
                    best=j
                    chosen=(it+1,rho.copy())
                if it<89:
                    x=oc(m,x,g)
            if chosen is None:
                w.writerow([seed,'','','',0,perf_counter()-tick])
            else:
                jr,_=Reference(32,c).solve(chosen[1])
                assert np.isclose(jr,best,rtol=1e-6)
                w.writerow([seed,best,jr,chosen[0],1,perf_counter()-tick])
            if (seed-9999)%16==0:
                print(seed,perf_counter()-start,flush=True)
    Path('runs/fine_reference_cost.json').write_text(json.dumps(dict(wall=perf_counter()-start,cpu=process_time()-cpu)))

if __name__=='__main__':
    main()
