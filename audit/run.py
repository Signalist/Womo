"""Execute one audited experiment with bounded wall time and independent logs."""
import datetime
import hashlib
import importlib.metadata
import json
import os
import resource
import platform
import subprocess
import sys
import time
from pathlib import Path

d=Path(sys.argv[1]).resolve()
cmd=[sys.executable,'-u','experiment.py']
env=dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
log=d/'runs'/stamp
log.mkdir(parents=True)
meta={'command':cmd,'cwd':str(d),'timeout_s':600,'threads':1,'python':sys.version,'platform':platform.platform(),'libraries':{n:importlib.metadata.version(n) for n in ['numpy','scipy','scikit-learn','h5py']},'seed_and_config':json.loads((d/'config.json').read_text()),'inputs_sha256':{p:hashlib.sha256((d/p).read_bytes()).hexdigest() for p in ('experiment.py','config.json','protocol.json')}}
for name in ('config.json','experiment.py','protocol.json'):
    (log/name).write_bytes((d/name).read_bytes())
t=time.monotonic()
with (log/'stdout.txt').open('w') as out,(log/'stderr.txt').open('w') as err:
    proc=subprocess.run(['timeout','595',*cmd],cwd=d,env=env,stdout=out,stderr=err)
usage=resource.getrusage(resource.RUSAGE_CHILDREN)
meta.update(user_s=usage.ru_utime,sys_s=usage.ru_stime,peak_rss_KiB=usage.ru_maxrss)
meta.update(exit_code=proc.returncode,wall_s=time.monotonic()-t,started_utc=stamp)
if proc.returncode==0:
    for name in ('result.json','rows.csv'):
        (log/name).write_bytes((d/name).read_bytes())
(log/'execution.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
print(d.name,log.name,proc.returncode,meta['wall_s'])
sys.exit(proc.returncode)
