"""Check the delivered report and independently recompute its main table values."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
def obj(p):return json.loads((root/p).read_text())
def rows(p):
    with (root/p).open() as f:return list(csv.DictReader(f))
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
report=(root/'REPORT.md').read_text()
headers=re.findall(r'^## Task (\d+)\. ',report,re.M)
assert headers==[f'{i:02}' for i in range(1,14)]
links=[u for u in re.findall(r'\]\(([^)]+)\)',report) if not u.startswith('https://')]
assert all((root/u).exists() for u in links)
assert all(obj(f'task_{i}/sources.json') and obj(f'task_{i}/data.json') for i in headers)
selected=[i for i in headers if obj(f'task_{i}/protocol.json')['selection']=='RUN']
assert selected==['07','09','13']
out={'sections':len(headers),'valid_relative_links':len(links),'experimental_tasks':selected,'runs':[]}
for file in sorted(root.glob('task_*/**/execution.json')):
    e=json.loads(file.read_text());d=file.parent
    assert (d/'stdout.txt').exists() and (d/'stderr.txt').exists()
    if e['exit_code']==0:
        for k in ('config.json','experiment.py','protocol.json'):
            assert h(d/k)==e['inputs_sha256'][k] and h(d/k)==h(d.parents[1]/k)
        assert h(d/'result.json')==h(d.parents[1]/'result.json')
    out['runs'].append(dict(file=str(file.relative_to(root)),exit=e['exit_code'],wall_s=e.get('wall_s')))
out['cumulative_experiment_wall_s']=sum(e['wall_s'] or 0 for e in out['runs'])
assert out['cumulative_experiment_wall_s']<3600
for run in ['task_09','task_09/replication_2','task_09/replication_3']:
    allrows=rows(run+'/rows.csv'); sums=obj(run+'/result.json')
    cfg=obj(run+'/config.json')
    for s in sums:
        g=[v for v in allrows if int(v['n'])==s['n'] and s['beta']==float(v['beta']) and v['method']==s['method']]
        assert len(g)==len({v['seed'] for v in g})==cfg['seeds']
        assert np.isclose(np.mean([float(v['error']) for v in g]),s['mean_error'])
    traces=defaultdict(list)
    for r in rows(run+'/queries.csv'):
        traces[r['seed'],r['beta'],r['policy']].append((int(r['candidate_id']),float(r['observed'])))
    assert len(traces)==cfg['seeds']*len(cfg['unmodeled_biharmonic'])*len({s['method'] for s in sums})
    for (seed,beta,policy),trace in traces.items():
        assert len(trace)==len({i for i,y in trace})==128 and trace[:4]==traces[seed,beta,'sobol'][:4]
for g in obj('task_07/result.json'):
    family,noise,method=g['group']
    v=[r for r in rows('task_07/rows.csv') if r['excitation']==family and float(r['noise'])==noise and r['method']==method]
    assert len(v)==g['total'] and sum(int(r['support_ok']) for r in v)==g['support']
    assert all(int(r['test_seed'])!=int(r['train_seed']) for r in v)
    assert np.isclose(g['forced_error'],np.median([float(r['forced_error']) for r in v if r['forced_error']]))
b=obj('task_07/burgers/result.json')
assert h(root/'task_07/burgers/burgers.mat')==b['data_sha256']
for g in b['groups']:
    v=[r for r in rows('task_07/burgers/rows.csv') if r['method']==g['method'] and float(r['noise'])==g['noise']]
    assert len(v)==g['n'] and sum(int(r['support']) for r in v)==g['support']
    assert np.isclose(np.median([float(r['forced']) for r in v]),g['forced'])
s=obj('task_13/split.json')
assert len(set(s['fit']+s['calibration']+s['test']))==2000 and [len(v) for v in s.values()]==[500,500,1000]
r=rows('task_13/rows.csv')
for g in obj('task_13/result.json')['rules']:
    flagged=[v for v in r if int(v[g['rule']])]
    assert len(flagged)==g['admitted'] and sum(float(v['max_error_ratio'])>1 for v in flagged)==g['false_admit']
assert len(obj('task_13/replay.json')['samples'])==72
out['data_read']={v['key']:v['status'] for v in obj('audit/data_probes.json')}
assert obj('audit/real_shard.json')['status']=='record_batch_read'
out['real_shard_sha256']=obj('audit/real_shard.json')['sha256']
out['report_sha256']=h(root/'REPORT.md')
out['verified']=True
(root/'audit/verification.json').write_text(json.dumps(out,indent=2)+'\n')
print('verified',out['sections'],'chapters,',len(links),'relative links,',round(out['cumulative_experiment_wall_s'],2),'experiment seconds')
