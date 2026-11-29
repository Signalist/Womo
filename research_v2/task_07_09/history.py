"""Recompute historic paired intervals, supports and selected simulations without changing v1."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil
import numpy as np

root=Path(__file__).resolve().parents[2]
out={}
def read(path):return json.loads(path.read_text())
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
for rel in ['task_09','task_09/replication_2','task_09/replication_3']:
    d=root/rel;c=read(d/'config.json');data=rows(d/'rows.csv')
    table=[]
    for orig in read(d/'result.json'):
        batch=[r for r in data if int(r['n'])==orig['n'] and float(r['beta'])==orig['beta']]
        by=lambda m:{int(r['seed']):float(r['error']) for r in batch if r['method']==m}
        a=by(orig['method']);b=by('sobol');assert a.keys()==b.keys()
        diff=np.array([a[i]-b[i] for i in sorted(a)])
        ix=np.random.default_rng(c['bootstrap_seed']).integers(0,len(a),(4000,len(a)))
        ci=np.percentile(diff[ix].mean(1),[2.5,97.5])
        assert np.allclose(ci,orig['paired_bootstrap95']) and np.isclose(np.mean(list(a.values())),orig['mean_error'])
        table.append([orig['n'],orig['beta'],orig['method'],np.mean(list(a.values())),diff.mean(),*ci])
    trace={}
    for r in rows(d/'queries.csv'):
        key=r['seed'],r['beta'],r['candidate_id']
        v=float(r['observed'])
        assert key not in trace or trace[key]==v
        trace[key]=v
    out[rel]=dict(table=table,shared_label_keys=len(trace),coefficient_columns=list(data[0]))
for rel in ['task_07','task_07/burgers']:
    d=root/rel;raw=rows(d/'rows.csv')
    groups={}
    for r in raw:
        group='|'.join([r.get('excitation','public'),r['noise'],r['method']]);groups.setdefault(group,[]).append(r)
    out[rel]={}
    for group,items in groups.items():
        coefs=np.array([[float(r[k]) for k in (['u','u_x','u_xx','d_x(u^2/2)'] if rel=='task_07' else ['u','u_x','u_xx','(u^2/2)_x'])] for r in items])
        truth=np.array([0,-.5,.08,0]) if rel=='task_07' else np.array([0,0,.1,-1])
        exact=np.all((coefs!=0)==(truth!=0),axis=1)
        assert sum(exact)==sum(int(r.get('support',r.get('support_ok'))) for r in items)
        out[rel][group]=dict(n=len(items),strict=int(sum(exact)),abs_1e3=int(np.all((abs(coefs)>1e-3)==(truth!=0),axis=1).sum()),forced_median=np.median([float(r.get('forced',r.get('forced_error'))) for r in items if r.get('forced',r.get('forced_error'))]))
# Re-execute the whole public Burgers check in isolated scratch.
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp);d=root/'task_07/burgers'
    for f in ['config.json','experiment.py','burgers.mat']:shutil.copy(d/f,p/f)
    subprocess.run([sys.executable,'experiment.py'],cwd=p,check=True)
    old=rows(d/'rows.csv');new=rows(p/'rows.csv')
    assert len(old)==len(new) and all(all(a[k]==b[k] if k=='method' else np.isclose(float(a[k]),float(b[k])) for k in a) for a,b in zip(old,new))
    out['burgers_replay_rows_equal']=len(old)
# The three-term CSV lacks the fitted beta. Refit each stored trace using only revealed labels.
from scipy.optimize import least_squares
d=root/'task_09/replication_3'
groups={}
for r in rows(d/'queries.csv'):
    groups.setdefault((r['seed'],r['beta'],r['policy']),[]).append(r)
with open('historic_third_coefficient.csv','w') as f:
    w=csv.writer(f);w.writerow(['seed','truth_beta','policy','budget','reaction','diffusion','fitted_k4'])
    for r in rows(d/'rows.csv'):
        t=groups[r['seed'],r['beta'],r['method']][:int(r['n'])]
        k=np.array([float(z['k']) for z in t]);dt=np.array([float(z['t']) for z in t]);y=np.array([float(z['observed']) for z in t])
        a=np.column_stack([dt,dt*k*k,dt*k**4/1000])
        c=least_squares(lambda p:np.exp(-a@p)-y,[.4,.09,.4],jac=lambda p:-np.exp(-a@p)[:,None]*a,bounds=([0,.001,0],[2,1,5])).x
        assert np.allclose(c[:2],[float(r['reaction']),float(r['diffusion'])],rtol=1e-7,atol=1e-8)
        w.writerow([r['seed'],r['beta'],r['method'],r['n'],*c[:2],c[2]/1000])
out['historic_run_exit_codes']={str(p.relative_to(root)):read(p)['exit_code'] for p in root.glob('task_*/**/execution.json')}
g=rows(root/'task_13/rows.csv');out['historic_gate']={k:[sum(int(r[k]) for r in g),sum(int(r[k])*(float(r['max_error_ratio'])>1) for r in g)] for k in ['archived_gate','tree_0']}
Path('history.json').write_text(json.dumps(out,indent=2)+'\n')
print('Historical tables, interventions and common-label consistency verified.')
