"""Prospective test of future never-sensed u only. No assertions about hidden v."""
from concurrent.futures import ProcessPoolExecutor
import torch
from learn import Recurrent
from evaluate import *
from world import generate

class SparseNet(Neural):
    def __init__(self,s,seed):
        self.torch=torch;torch.set_num_threads(1)
        self.net=Recurrent(1,'gru')
        self.net.load_state_dict(torch.load(f'runs/{s}_sparse_{seed}/best.pt',weights_only=True))
        self.net.eval();self.history=[]

def work(key):
    s,seed=key
    z=read_data(s,'sparse')
    rows=[]
    for v in (0,1):
        for name,m in [('sparse',SparseNet(s,seed)),('full',Neural(s,'gru',seed))]:
            rec=summarize(z,rollout(z,v,m),s)
            rows.extend(dict(system=s,seed=seed,layout=('locked','crossed')[v],supervision=name,id=r['id'],h=r['h'],u_mse=r['u']) for r in rec)
    return rows
if __name__=='__main__':
    for s in SYSTEMS:
        np.savez(f'data/{s}_sparse.npz',**generate(s,np.arange(92000,92128),128,12))
    with ProcessPoolExecutor(5) as pool:
        rows=[r for group in pool.map(work,[(s,n) for s in SYSTEMS for n in (11,17,23,37,41)]) for r in group]
    pd.DataFrame(rows).to_csv('results/partial_supervision.csv',index=False)
