"""Repeat the frozen wall protocols after touching every feature projection; no outcome-based changes."""
import json,sys,time
from pathlib import Path
from itertools import product
import numpy as np,pandas as pd
from common import *
folder=Path.cwd();sys.path.insert(0,str(folder))
first=folder==p1
if first:
    import correction as impl
    methods=['mpc','gn','exact_local','topk']
    fs_for=lambda m:[927,1631,2749] if m=='topk' else [927]
    for hold,m in product([1,3],methods):
        for fs in fs_for(m):impl.episode(811001,hold,fs,m)
    def runs():
        for s in range(956000,956020):
            for hold,m in product([1,3],np.roll(methods,s%4)):
                for fs in fs_for(m):yield impl.episode(s,hold,fs,str(m))
else:
    import study as impl
    cfg=impl.cfg;cal=json.loads((p2/'calibration.json').read_text())
    fs_for=lambda m:cfg['features'] if m not in ('numeric','mpc','value') else [927]
    for f,h,m in product(cfg['families'],cfg['holds'],cfg['methods']):
        for fs in fs_for(m):
            u,t,_=goal(cfg['dev_first'],f,h)
            if m=='mpc':classical(u,t[:3],f,h,1.)
            else:impl.score(m,u,bank(12345,0,24,3),t[:3],f,h,fs,1.)
    def runs():
        for s in range(cfg['test_first'],cfg['test_first']+cfg['test_count']):
            for f,h,term,m in product(cfg['families'],cfg['holds'],cfg['terminal_test'],np.roll(cfg['methods'],s%len(cfg['methods']))):
                for fs in fs_for(m):yield impl.episode(s,f,h,term,fs,str(m),'wall',cal[f'{f}_{h}'])
rows=[]
with open('resident.jsonl','x') as out:
    for r in runs():
        out.write(json.dumps(r)+'\n');rows.append(r)
for r in rows:
    u,t,_=goal(r['seed'],r.get('family','burgers'),r['hold']);a=np.array(r['actions'])
    y=rollout(u,a[None],r.get('family','burgers'),r['hold'],'numeric')
    assert abs(cost(y,a[None],t,r['hold'],r.get('term',1))[0]-r['J'])<1e-10
    r['ms']=np.mean([s['ms'] for s in r['steps']]);r['over']=np.mean([s['over'] for s in r['steps']])
d=pd.DataFrame(rows);group=['hold','method'] if first else ['family','hold','term','method']
d.groupby(group)[['J','success','ms','over']].mean().reset_index().to_csv('resident_summary.csv',index=False)
print(len(d),'identically warmed closed-loop episodes replayed.')
