"""Archive analysis-ready raw data and content hashes. Do not record credentials or env vars."""
from pathlib import Path
import json
import hashlib
from importlib.metadata import distributions
import platform
import sys
import sysconfig
import numpy as np
import pandas as pd
import torch

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def size(folder):return sum(f.stat().st_size for f in Path(folder).rglob('*') if f.is_file())
def gather(folder,pattern):
    return [dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(Path(folder).glob(pattern)) if p.is_file()]
def main():
    env=dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),torch=torch.__version__,
             cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),blas=np.__config__.CONFIG.get('Build Dependencies',{}),
             cgroup_cpu=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),numeric_threads=1)
    Path('configs/environment.json').write_text(json.dumps(env,indent=2))
    pins=sorted({(d.metadata['Name'],d.version) for d in distributions() if d.metadata.get('Name')})
    Path('configs/environment.lock').write_text(''.join(f'{k}=={v}\n' for k,v in pins))
    raw=Path('results/raw')
    raw.mkdir(exist_ok=True)
    for split in ('pilot','test','confirm','control','adapter'):
        paths=sorted(Path('runs',split).glob('*.csv'))
        df=pd.concat([pd.read_csv(p).assign(source=p.name) for p in paths])
        df.to_csv(raw/f'{split}.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    curves=[];summary=[]
    for path in sorted(Path('runs').glob('*/*curve.csv')):
        c=pd.read_csv(path);sysname,m,seed=path.parent.name.split('_')
        assert c.epoch.tolist()==list(range(1,101))
        curves.append(c.assign(system=sysname,model=m,seed=seed))
        summary.append(dict(system=sysname,model=m,seed=seed,supervision=("visible future u only" if m=="sparse" else "full field"),params=c.parameters[0],first_val=c.val_mse[0],
                            best_val=c.val_mse.min(),epoch=int(c.loc[c.val_mse.idxmin(),'epoch']),last_val=c.val_mse.iloc[-1],
                            elapsed=c.sec.iloc[-1],checkpoint=str(path.parent/'best.pt'),sha256=digest(path.parent/'best.pt')))
    assert len(curves)==40
    pd.concat(curves).to_csv('results/training_curves.csv',index=False)
    meta=pd.DataFrame(summary)
    meta.to_csv('results/training_runs.csv',index=False)
    files=gather('data','*.npz')+gather('data/realpde','*.arrow')
    for row in files:
        if row['path'].endswith('.npz'):
            with np.load(row['path']) as z:
                row.update(ids=[int(z['ids'][0]),int(z['ids'][-1])],n=len(z['ids']),field_shape=z['x'].shape)
    Path('results/data_manifest.json').write_text(json.dumps(files,indent=2))
    raw_bytes=sum(f['bytes'] for f in files if f['path'].endswith('.arrow'))
    ledger=dict(gpu_jobs=[],gpu_hours=0,gpu_preflight='BLOCKED expired native OAuth; also existing session verification failed. No submission; priority 6 unverified.',
                model_training_runs=len(meta),train_updates=len(meta)*100*16,sum_training_process_wall_s=float(meta.elapsed.sum()),
                downloaded_release_bytes=raw_bytes,data_files_bytes=sum(v['bytes'] for v in files),runs_bytes=size('runs'),
                measurement='CPU training wall seconds summed over overlapping runs. Total billed CPU hours and network protocol overhead were not metered. Release bytes count validated payloads.',
                max_gpu_concurrency=2,exploration_gpu_hour_ceiling=12,stage_gpu_hour_ceiling=96,data_ceiling_GiB=100)
    Path('results/resources.json').write_text(json.dumps(ledger,indent=2))
    Path('results/run_manifest.json').write_text(json.dumps(gather('runs','*/*.csv')+gather('results','*.csv')+gather('results/raw','*.gz'),indent=1))
if __name__=='__main__':main()
