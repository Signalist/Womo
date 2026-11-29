"""Check frozen source, numerical completions, public deliverables and the local compute ledger."""
import hashlib,json,platform,re,subprocess
from importlib.metadata import version
from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
p1,p2,p3=sorted(root.glob('path_*'))
hist='4b0142697cddec0b03603b1a52330fc109d9798e'
assert not subprocess.check_output(['git','diff','--name-only',hist,'--','.',':!research_v3'],cwd=root.parent,text=True).strip()
for folder,commit in [(p1,'7cf6c4f'),(p2,'7cf6c4f')]:
    for f,h in read(folder/'frozen.json')['sha256'].items():
        assert digest(root/f)==h
        assert hashlib.sha256(subprocess.check_output(['git','show',f'{commit}:research_v3/{f}'],cwd=root)).hexdigest()==h
for f in ['config.json','experiment.py','design.py']:
    assert subprocess.check_output(['git','show',f'396c9ea:research_v3/{p3.name}/{f}'],cwd=root)==(p3/f).read_bytes()
runs=sorted([*root.glob('runs/*/execution.json'),*root.glob('path_*/runs/*/execution.json')])
assert len(runs)==len(list(root.glob('runs/*')))+len(list(root.glob('path_*/runs/*')))
known={digest(p) for p in (root/'versions').glob('*.py')}
ledger=[]
for f in runs:
    meta=read(f);assert meta['wall_s']<600 and meta['gpu_count_used']==0
    for s in ['stdout.txt','stderr.txt']:assert (f.parent/s).is_file()
    for k,h in meta['sha256'].items():
        assert digest(root/k)==h or h in known,(f,k,h)
    ledger.append(dict(path=str(f.parent.relative_to(root)),wall_s=meta['wall_s'],cpu_user_s=meta['user_cpu_s'],cpu_sys_s=meta['sys_cpu_s'],exit=meta['exit_code']))
failed=[r['path'] for r in ledger if r['exit']];assert set(failed)=={p1.name+'/runs/analysis',p2.name+'/runs/analysis'}
for p in [p1,p2]:assert read(p/'runs/analysis_fixed/execution.json')['exit_code']==0
for p,count in [(p1,2880),(p2,3840)]:
    d=pd.concat([pd.read_json(p/(m+'_0.jsonl'),lines=True) for m in ['work','wall']])
    assert len(d)==count and (d.steps.map(len)==6).all() and d.failed.sum()==0
    assert len(pd.read_csv(p/'control_paired.csv'))>100 and (p/'resident_summary.csv').exists()
assert len(pd.read_json(p1/'correction.jsonl',lines=True))==240 and len(pd.read_json(p1/'proposal_check.jsonl',lines=True))==256
assert read(p2/'replay.json')['replayed']==3840 and read(p1/'replay.json')['replayed']==3136
assert len(pd.read_csv(p3/'test.csv'))==4320 and len(pd.read_csv(p3/'edge.csv'))==8160
assert len(pd.read_csv(p3/'classical_check.csv'))==16*3*2*6
assert len(pd.read_csv(p3/'physical_check.csv'))==16*3*4*6
assert len(pd.read_csv(p3/'time_only_fixed.csv'))==1536
# Confirm the published reproduction CLI gives the same decisions and scores (timing is machine-dependent).
scratch=list(root.glob('.reproduction-*/research_v3/path_02_decision_relevant_response/work_0.jsonl'))
if scratch:
    cand=pd.read_json(scratch[-1],lines=True);base=pd.read_json(p2/'work_0.jsonl',lines=True)
    keys=['seed','family','hold','term','method','fs']
    cmp=cand.merge(base,on=keys,validate='one_to_one');assert len(cmp)==240 and np.allclose(cmp.J_x,cmp.J_y,atol=1e-12)
    assert all(np.array_equal(a,b) for a,b in zip(cmp.actions_x,cmp.actions_y))
wall=sum(r['wall_s'] for r in ledger);assert wall<3600
files=[p for p in root.rglob('*') if p.is_file() and not any(a.startswith('.') or a=='__pycache__' for a in p.relative_to(root).parts)]
res=dict(base_commit=hist,compute_commands=len(ledger),wall_sum_s=wall,user_cpu_sum_s=sum(r['cpu_user_s'] for r in ledger),system_cpu_sum_s=sum(r['cpu_sys_s'] for r in ledger),longest_command_s=max(r['wall_s'] for r in ledger),gpu_seconds=0,hardware=read(runs[0])['cpu'],platform=platform.platform(),python=platform.python_version(),packages={k:version(k) for k in ['numpy','scipy','pandas','numba','matplotlib']},downloaded_training_data_bytes=0,public_artifact_bytes_before_ledger=sum(p.stat().st_size for p in files if p.name!='resources.json'),only_nonzero_exits=failed,affinity='Single BLAS/OMP/JIT threads. Main path 1 pool/work/wall pinned to logical CPU 4/6/8; path 2 offline/work/wall to 5/7/9, on the same host. Fully warmed wall repeats on 8/9. Independent path 3 worlds use at most six local worker processes.',ledger=ledger)
(root/'resources.json').write_text(json.dumps(res,indent=2)+'\n')
report=(root/'REPORT.md').read_text();assert len(re.findall(r'^## ',report,re.M))==3
for link in re.findall(r'\[[^\]\n]+\]\(([^)\n]+)\)',re.sub(r'\$[^$\n]*\$','',report)):
    if not link.startswith('https://'):assert (root/link).exists(),link
print({k:v for k,v in res.items() if k in ['compute_commands','wall_sum_s','user_cpu_sum_s','system_cpu_sum_s','longest_command_s','public_artifact_bytes_before_ledger']})
