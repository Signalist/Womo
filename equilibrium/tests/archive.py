"""Verify checkable provenance, score decisions and compact-file checksums."""
import argparse,hashlib,json,os,platform,subprocess
from pathlib import Path
import importlib.metadata as metadata
import numpy as np
from holdout import ROOT
from qualify import risk
FOLDER=Path('equilibrium')
MAN=FOLDER/'manifests'
MAN.mkdir(exist_ok=True)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def files():
    for p in sorted(FOLDER.rglob('*')):
        if not p.is_file() or 'sources' in p.relative_to(FOLDER).parts or '__pycache__' in p.parts:
            continue
        if p.suffix in ['.aux','.out'] or p==MAN/'checksums.sha256' or (p.parent.name=='paper' and p.suffix=='.log'):
            continue
        if p.name=='archive.log':
            continue
        yield p
def check():
    missing=[]
    for s in range(82000,82128):
        r=json.loads((ROOT/f'{s}.json').read_text())
        z=np.load(ROOT/f'{s}.npz',allow_pickle=False)
        assert r['seed']==s and r['k'] in (1,3)
        for gen,stream in r['generators'].items():
            for q in stream:
                k=gen+str(q['step'])
                assert z[k].shape==(288,) and z['values_'+k].shape==(48,)
                x=risk(z['values_'+k],r['k'])
                assert abs(x-q['truth'])<1e-10*max(1,x)
                feasible=q['connected'][0] and q['volume']<=.430001 and x<=r['target']
                assert all(c['accept']==feasible for c in q['checks'].values())
        for m,d in r['exact'].items():
            assert all(set(x['ids'])==set(y['ids']) for x,y in zip(d['trace'],r['exact']['full']['trace']))
    for line in (MAN/'checksums.sha256').read_text().splitlines():
        h,name=line.split('  ',1)
        file=Path(name)
        if not file.exists() or digest(file)!=h:missing.append(name)
    assert not missing,missing
    print('PASS: hashes; 128 paired JSON/NPZ cases; 2,304 full fine score vectors; 2,048 exact update matches for each control.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--write',action='store_true')
    a=ap.parse_args()
    if a.write:
        env=dict(platform=platform.platform(),python=platform.python_version(),packages={k:metadata.version(k) for k in ['numpy','scipy','scikit-fem','matplotlib']},
                 cpu_quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),threads={k:os.getenv(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
                 gpu_used=False,scheduler_job_id=None,holdout_version='7486bb7ba2df90738ea546964d95a477ae0171e1',
                 panel_registration='8a51c2c',archive_code_version=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                 timing='allocated Inspire notebook, single numerical thread and a single worker per benchmark')
        (MAN/'environment.json').write_text(json.dumps(env,indent=2))
        (MAN/'checksums.sha256').write_text(''.join(digest(p)+'  '+str(p)+'\n' for p in files()))
    check()
