import json
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from physical import Elastic,task
from synthesis import density_interp,neighbours
from flowspace import histories,dual_path
from elasticity import volume_fit

s=Elastic(16)
cs=Elastic(8)
start,cpu=perf_counter(),process_time()
t=perf_counter()
data=histories(s,range(61000,61036))
np.savez('equilibrium/data/histories.npz',**data)
print('bank',perf_counter()-t,flush=True)
rows=[]
for seed in range(62100,62124):
    rank=1+seed%2
    Z=task(seed,rank)
    uni=np.full(s.n,s.volume)
    _,_,_,ref,tr=s.path(Z,uni,90)
    row=dict(seed=seed,rank=rank,reference=min(ref),methods={})
    def put(n,js,ts,**kw):
        row['methods'][n]=dict(js=list(js),t=list(ts),**kw)
    xc,_,_,_,tc=cs.path(Z,np.full(cs.n,cs.volume),22)
    xc=volume_fit(s.mesh,xc.reshape(8,16).repeat(2,0).repeat(2,1).ravel()*.8+.2*s.volume)
    for name,x,over in [('uniform',uni,0),('coarse',xc,tc),('interp',density_interp(s,data,Z),0),
                        ('retrieved',volume_fit(s.mesh,.8*data['x'][neighbours(data,Z,1)[0]]+.2*s.volume),0)]:
        _,_,_,j,t=s.path(Z,x,36)
        put(name,j,over+np.arange(1,37)*t/36)
    for name,settings in [('dual4',(4,[0,2],4)),('dual8',(8,[0,2],5)),('final_only',(6,[2],5))]:
        t=perf_counter()
        _,j,upper=dual_path(s,data,Z,settings,9)
        ts=perf_counter()-t
        assert np.all(upper>=j*(1-1e-7))
        put(name,j,np.arange(1,len(j)+1)*ts/len(j),upper=upper.tolist())
    rows.append(row)
    if len(rows)%8==0: print('done',len(rows),perf_counter()-start,flush=True)
out=dict(rows=rows,wall=perf_counter()-start,cpu=process_time()-cpu,main_solves=s.factorizations,coarse_solves=cs.factorizations)
Path('equilibrium/results/development.json').write_text(json.dumps(out))
for rank in [1,2]:
    rs=[r for r in rows if r['rank']==rank]
    for name in rs[0]['methods']:
        relative=np.array([np.array(r['methods'][name]['js'])/r['reference'] for r in rs])
        terms=[]
        for g,r in zip(relative,rs):
            t=np.array(r['methods'][name]['t'])
            ok=np.flatnonzero(g<=1.05)
            terms.append(t[ok[0]] if len(ok) and t[ok[0]]<=.12 else .12)
        print(rank,name,'initial and final median ratio',np.round(np.median(relative[:,[0,-1]],axis=0),3),'success',sum(np.min(relative,axis=1)<=1.05),'restricted ms',round(1000*np.mean(terms),1))
