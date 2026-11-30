"""Record one local experiment, including its inputs, runtime and code identity."""
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone

root = Path(__file__).resolve().parent
task, label, *arguments = sys.argv[1:]
folder = next(root.glob('task_' + task + '_*'))
dest = folder / 'runs' / label
dest.mkdir(parents=True, exist_ok=False)
v2 = root.parent / 'research_v2'
paths = [root, root.parent / 'research_v3', v2 / 'task_05_10', v2]
env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)),
           NUMBA_CACHE_DIR='/tmp/womo_v4_numba_' + str(os.getuid()),
           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
           NUMBA_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
cmd = [sys.executable, '-u', *arguments]
sources = [*root.rglob('*.py'), *root.glob('*/protocol.json'), *root.glob('*/selection.json')]
log = dict(command=cmd, cwd=folder.name, timestamp=datetime.now(timezone.utc).isoformat(),
           revision=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
           hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
           python=platform.python_version(), libraries={p:metadata.version(p) for p in ['numpy','scipy','numba','torch']},
           cpu=next(x.split(':')[-1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),
           threads=1, workers=1, gpu_seconds=0, timeout_seconds=580)
baseline = resource.getrusage(resource.RUSAGE_CHILDREN)
start = time.perf_counter()
with (dest/'stdout.txt').open('w') as out, (dest/'stderr.txt').open('w') as err:
    status = subprocess.run(['timeout','580',*cmd], cwd=folder, env=env, stdout=out, stderr=err).returncode
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
log.update(wall_s=time.perf_counter()-start,user_s=usage.ru_utime-baseline.ru_utime,system_s=usage.ru_stime-baseline.ru_stime,
           cpu_accounting="child counter delta",exit_code=status)
(dest/'execution.json').write_text(json.dumps(log, indent=2)+'\n')
print(task,label,status,log['wall_s'])
sys.exit(status)
