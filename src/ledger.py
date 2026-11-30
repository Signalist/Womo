"""Record provenance and an auditable resource inventory of executed experiments."""
from pathlib import Path
import hashlib
import os
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from study import save_json

def sha(path):
    return hashlib.file_digest(Path(path).open('rb'),'sha256').hexdigest()

def main():
    dirs=['src','tests','configs','results','reports','runs','data']
    stages={}
    for p in Path('runs').glob('*_cost.json'):
        stages[p.stem[:-5]]=json.loads(p.read_text())
    for p in ['physics','smoke']:
        d=json.loads(Path(f'results/{p}.json').read_text())
        stages[p]={k:d[k] for k in ['cpu','wall']}
    package_names=['numpy','scipy','scikit-fem','pandas','matplotlib','pyarrow','pillow','numba','requests']
    save_json('data/manifests/environment.json',dict(python=sys.version,platform=platform.platform(),packages={n:version(n) for n in package_names},
        host=platform.node(),threads={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']},
        job_id=None,hardware='allocated Inspire Studio interactive CPU, 20 logical cores cgroup quota, experiments single-process, one numeric thread',
        cuda_used=False,study_freeze='ef573f8',remote_head='cb6939892f8328d34bfe6383e74c6d098300357d',
        inherited_files={p:sha('../womo/'+p) for p in ['REPORT.md','task_11/protocol.json','task_11/data.json','research_v4/REPORT.md','research_v4/resources.json']}))
    phases={}
    def add(name,fine=0,coarse=0,ind=0,refined=0,refined_ind=0,tangent=0):
        phases[name]=dict(Q4_32x16=fine,Q4_16x8=coarse,skfem_32x16=ind,Q4_64x32=refined,skfem_64x32=refined_ind,
                          tangent_backsolve=tangent)
    add('physics_and_smoke',33*5,ind=33)
    add('bank',40*55)
    for name,n,b in [('dev',32,9),('select',16,6),('test',128,6)]:
        add(name,n*(90+b*36),n*22,n*(1+2*b))
    add('training_joint_labels',5*240,tangent=5*192)
    add('score_select_first_and_revised',32,32*4)
    add('score_test',128,128*4)
    replay=json.loads(Path('results/audit_summary.json').read_text())['stream']
    add('streaming',sum(a['actual_fine'] for a in replay.values()),ind=512)
    add('refinement_final_and_hit',ind=768,refined_ind=1536)
    add('fine_optimization_reference',refined=90*128,refined_ind=128)
    add('tangent_unit_check',3,tangent=1)
    import csv
    records=list(csv.DictReader(open('results/streaming.csv')))
    for m in ['r0','response0']:
        r=next(z for z in records if z['method']==m and z['seed']=='10000')
        add('cold_'+m,3*(int(r['charged'])-1),ind=3)
    storage={name:sum(p.stat().st_size for p in Path(name).rglob('*') if p.is_file())
             for name in ['src','tests','configs','data','results','runs','reports','sources','.venv','.cache']}
    measured_cpu=sum(r['cpu'] for r in stages.values() if 'cpu' in r)+sum(r['cpu'] for r in stages['train']['fits'])
    measured_wall=sum(r['wall'] for r in stages.values() if 'wall' in r)+sum(r['wall'] for r in stages['train']['fits'])+stages['train']['downstream_fit_and_inputs_s']
    save_json('results/resources.json',dict(stages=stages,solve_inventory=phases,storage_bytes_at_capture=storage,
        measured_stage_wall_sum_s=measured_wall,measured_stage_cpu_sum_s=measured_cpu,
        public_sample='64x64: OAT CPU 3 direct solve attempts (one residual integration failure, one mapping mismatch, one pass); independent assembly/solve 2. Separate from synthetic inventory.',
        duplicate_cost='All four candidate trajectories in counterfactual audit were actually unrolled and counted; model policy endpoints reuse those traces. Streaming charges only implemented online work. Do not add virtual policy costs to measured audit costs.',
        unavailable='Network, dependency install, CLI auth, bootstrap/report rendering, imports and early source probes not all process-timed. Logged stage time is a lower bound for total research wall/CPU cost. Staged times may overlap.'))
    files=[p for root in dirs for p in Path(root).rglob('*') if p.is_file()]
    files += [Path(p) for p in ['README.md','STATUS.md','decision_log.md','evidence_ledger.md','novelty_matrix.md','env.sh','resource_budget.yaml']]
    with Path('data/manifests/checksums.sha256').open('w') as f:
        for p in sorted(files):
            if p.suffix not in ['.private','.pyc'] and p.name not in ['checksums.sha256','manifest.log','check.log']:
                f.write(sha(p)+'  '+str(p)+'\n')
if __name__=='__main__':
    main()
