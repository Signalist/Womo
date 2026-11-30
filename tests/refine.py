"""Refine the *physical density* without re-filtering or redesigning."""
from pathlib import Path
from time import perf_counter as now,process_time
import csv,json
import numpy as np
from skfem import asm
from scipy.sparse.linalg import spsolve
from elasticity import Condition,Mesh
from reference import Reference,elastic

def run():
    start=now()
    cpu=process_time()
    with open('results/refine.csv','w',newline='') as handle:
        writer=csv.writer(handle)
        writer.writerow(['seed','branch','state','J32','J64','volume','grayness','binary_J32','binary_connected','fine_meets_original_target'])
        for path in sorted(Path('runs/test').glob('*.json')):
            row=json.loads(path.read_text())
            m=Mesh(16,Condition.draw(row['seed']))
            r=Reference(32,m.c)
            same=Reference(16,m.c)
            with np.load(path.with_suffix('.npz')) as states:
                for name,b in row['branch'].items():
                    for label,j in [('hit',b['J_hit']),('final',b['final'])]:
                        x=states[name+'_'+label]
                        rho=m.H@x
                        fine=rho.reshape(16,32).repeat(2,axis=0).repeat(2,axis=1).ravel()
                        jf,_=r.solve(fine)
                        binary_j=connected=''
                        if label=='final':
                            binary=np.zeros_like(rho)
                            k=int(np.floor(m.c.volume*rho.size))
                            binary[np.argsort(-rho,kind='stable')[:k]]=1
                            binary_j,_=same.solve(binary)
                            connected=int(m.connected(binary))
                        writer.writerow([row['seed'],name,label,j,jf,rho.mean(),np.mean(4*rho*(1-rho)),
                            binary_j,connected,int(m.connected(rho) and jf<=row['threshold'])])
    Path('runs/refine_cost.json').write_text(json.dumps(dict(cpu=process_time()-cpu,wall=now()-start)))

if __name__=='__main__':
    run()
