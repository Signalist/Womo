import json
import time
from pathlib import Path
import numpy as np
from control_env import cfg,dt,initial,n,stream,train_actions,truth_path
from models import features,linear

def solve(data,method,permuted):
    struct=method.startswith('structured');paired=method.endswith('pair')
    dim=7+cfg['random_features']
    gram=np.zeros((dim,dim));rhs=np.zeros(dim)
    dg=np.zeros_like(gram);dr=np.zeros_like(rhs);nr=nd=0
    for i,(states,act) in enumerate(zip(data['states'],data['actions'])):
        a=permuted[i] if method=='shuffled' else np.zeros_like(act) if method=='noaction' else act
        u=states[:,:-1].reshape(-1,n)
        a=a.reshape(-1,2); y=(states[:,1:].reshape(-1,n)-linear(u,a))/dt
        x=features(u,a,struct)
        if paired:
            xp=x.reshape(8,-1,n,dim)[:,0];yp=y.reshape(8,-1,n)[:,0]
            dx=(xp[1:]-xp[0]).reshape(-1,dim);dy=(yp[1:]-yp[0]).ravel()
            dg+=dx.T@dx;dr+=dx.T@dy;nd+=len(dy)
        x=x.reshape(-1,dim);y=y.ravel()
        gram+=x.T@x;rhs+=x.T@y;nr+=len(y)
    gram/=nr;rhs/=nr
    if paired:
        gram+=cfg['response_weight']*dg/nd;rhs+=cfg['response_weight']*dr/nd
    return np.linalg.solve(gram+cfg['ridge']*np.eye(dim),rhs)

def main():
    start=time.perf_counter();ids=np.arange(cfg['train_first'],cfg['train_first']+cfg['train_groups'])
    states=[];actions=[]
    for seed in ids:
        u=initial(stream(seed,1).random(6),n);a=train_actions(seed)
        states.append(np.concatenate((np.broadcast_to(u,(8,1,n)),truth_path(u,a)),axis=1));actions.append(a)
    data=dict(group_ids=ids,states=np.stack(states),actions=np.stack(actions),trajectory_ids=np.arange(len(ids)*8).reshape(-1,8))
    np.savez_compressed('training.npz',**data);gen=time.perf_counter()-start
    arr=data['actions'];permuted=stream(123456,4).permutation(arr.reshape(-1,2),axis=0).reshape(arr.shape)
    models={};timing={}
    for method in cfg['methods']:
        if method in ('linear','linear_mpc','numerical'):continue
        start=time.perf_counter();models[method]=solve(data,method,permuted);timing[method]=time.perf_counter()-start
    np.savez('weights.npz',**models)
    Path('training.json').write_text(json.dumps(dict(generate_and_save_s=gen,fit_s=timing,train_groups=len(ids),experiments=len(ids)*8,segments=arr.shape[2],transitions=arr.size//2,observations_per_state=n,readouts={m:len(w) for m,w in models.items()},action_types=['zero','single-axis constant +/-','single-axis sign switch','alternating axes'],seeds=[int(ids[0]),int(ids[-1])]),indent=2)+'\n')
if __name__=='__main__':main()
