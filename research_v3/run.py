"""Run a single experimental command locally with isolated caches, unmodified historic sources and cost accounting."""
import datetime,hashlib,json,os,platform,resource,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent
folder=root/sys.argv[1];dest=folder/'runs'/sys.argv[2];dest.mkdir(parents=True,exist_ok=False)
cmd=[sys.executable,'-u',*sys.argv[3:]]
v2=root.parent/'research_v2'
env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[root,v2/'task_05_10',v2])),NUMBA_CACHE_DIR=str(root/'.jit'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[*root.glob('*.py'),*root.glob('path*/*.py'),*root.glob('path*/*config.json'),*root.glob('path*/calibration.json'),*root.glob('path*/weights*.npz')]
meta=dict(cmd=cmd,cwd=folder.name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),sha256={str(p.relative_to(root)):digest(p) for p in files},cpu=next((l.split(':')[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),''),python=platform.python_version(),gpu_count_used=0,threads=1,timeout_s=580)
tic=time.perf_counter()
with (dest/'stdout.txt').open('w') as out,(dest/'stderr.txt').open('w') as err:
    rc=subprocess.run(['timeout','580',*cmd],cwd=folder,env=env,stdout=out,stderr=err).returncode
r=resource.getrusage(resource.RUSAGE_CHILDREN);meta.update(exit_code=rc,wall_s=time.perf_counter()-tic,user_cpu_s=r.ru_utime,sys_cpu_s=r.ru_stime,peak_rss_kib=r.ru_maxrss)
(dest/'execution.json').write_text(json.dumps(meta,indent=2)+'\n');print(dest.name,rc,meta['wall_s']);sys.exit(rc)
