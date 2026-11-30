"""Sum recorded paid work, without counting covariant frames as experiments."""
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
from volumes import HERE,NAMES

def read(p):return json.loads(p.read_text())
def archive():
    costs={}
    for profile in ('runs','published'):
        items=[r for name in NAMES for group in ('locations','searches')
               for arms in read(HERE/profile/(name+'_'+group+'.json')) for r in arms.values()]
        costs[profile]=dict(deployments=len(items),material_solves=sum(sum(len(z['diag']['ids']) for z in r['trace']) for r in items),
                            seconds=sum(r['seconds'] for r in items),worker_cpu=sum(r['worker_cpu'] for r in items),
                            client_cpu=sum(r['client_cpu'] for r in items))
    audit=read(HERE/'audit.json')
    costs['transport_audits']=dict(independent_stencil_solves=4*24*9,cpu=sum(a['cpu'] for a in audit.values()))
    costs['larger_scale']=dict(solves=8,cpu=sum(r['cpu'] for r in read(HERE/'scale.json').values()))
    for stage in ('steel_dev','steel','steel_loaded'):
        cases=read(HERE/(stage+'.json'))['rows']
        methods=[v for c in cases for v in c['methods'].values()]
        costs[stage]=dict(ref_coarse=sum(c['reference_coarse'] for c in cases),deployment_coarse=sum(v['coarse'] for v in methods),
                          deployment_fine=sum(v['fine'] for v in methods),reference_fine=len(cases)*6*4+1,
                          seconds=sum(v['seconds'] for v in methods),worker_cpu=sum(v['worker_cpu'] for v in methods),
                          client_cpu=sum(v['client_cpu'] for v in methods))
    for f in ('tcp','live'):
        summary=read(HERE/'fluid'/(f+'.json'))
        rr=[v for r in summary['rows'] for v in r['methods'].values()]
        costs['fluid_'+f]=dict(catalogue_requests=len(rr),new_PDE_trajectories=16 if f=='live' else 0,
                               seconds=sum(v['seconds'] for v in rr),worker_cpu=sum(v['worker_cpu'] for v in rr),
                               client_cpu=sum(v['client_cpu'] for v in rr))
    costs['separate_reintegration']=read(HERE/'fluid/integration.json')['integrate_s']
    costs['controlled_source_payload_bytes']=sum(v['bytes'] for r in read(HERE/'fluid/controlled_sources.json') for v in r['segments'])
    # Recorded environment at decision time; never read authentication variables.
    import scipy
    return dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,threads=1,gpu=0,
                scheduler_job_id=None,costs=costs,
                exclusions='Staged network acquisition, pilot debug runs, full-trajectory checks, compilation and human time are not included in matched online costs.')
if __name__=='__main__':print(json.dumps(archive(),indent=2))
