"""Record bounded, single-threaded scientific commands and the source revision."""
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

base=Path(__file__).resolve().parent
folder=base/sys.argv[1]
name=sys.argv[2]
cmd=[sys.executable,'-u',*sys.argv[3:]]
log=folder/'runs'/name
log.mkdir(parents=True,exist_ok=False)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
env['PYTHONPATH']=str(base)+os.pathsep+env.get('PYTHONPATH','')
env['NUMBA_CACHE_DIR']=str(base/'.jit')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[*base.glob('*.py'),*folder.glob('*.py'),*folder.glob('*config.json')]
meta=dict(command=cmd,cwd=folder.name,revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=base,text=True).strip(),sha256={str(f.relative_to(base)):digest(f) for f in files},start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),limit_s=590,python=platform.python_version(),packages={n:importlib.metadata.version(n) for n in ['numpy','scipy','numba','scikit-learn','pandas']},blas_threads=1)
t=time.monotonic()
with (log/'stdout.txt').open('w') as out,(log/'stderr.txt').open('w') as err:
    rc=subprocess.run(['timeout','590',*cmd],cwd=folder,env=env,stdout=out,stderr=err).returncode
ru=resource.getrusage(resource.RUSAGE_CHILDREN)
meta.update(exit_code=rc,wall_s=time.monotonic()-t,user_s=ru.ru_utime,system_s=ru.ru_stime,peak_rss_kib=ru.ru_maxrss)
(log/'execution.json').write_text(json.dumps(meta,indent=2)+'\n')
print(folder.name,name,rc,round(meta['wall_s'],2))
sys.exit(rc)
