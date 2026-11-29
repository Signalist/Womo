"""Recheck local assets read-only; name search is scoped to research directories."""
import importlib.metadata
import json
import os
import platform
import re
import subprocess
from pathlib import Path

import h5py
import numpy as np

root=Path(__file__).resolve().parents[1]
home=root.parents[1]
areas=[home/k for k in ('PRJ','OLD-PRJ','OLD-OLD','PAPER','NHP-FNO-artifacts','MATMAT')]
cmd=['rg','--files','--hidden','-g','!**/.git/**','-g','!womo/**','-g','!**/womo/**',*map(str,areas)]
files=subprocess.run(cmd,capture_output=True,text=True,timeout=90)
names=[l for l in files.stdout.splitlines() if re.search(r'dipred|(?:^|[/_ .-])xpf(?:[/_. -]|$)',l,re.I)]
cmd2=['rg','-i','-l','--max-filesize','1M','-g','*.md','-g','*.py','-g','*.yaml','-g','*.toml','-g','*.json','-g','!**/womo/**','-g','!**/site-packages/**','-g','!**/runtime/deps/**',r'\b(dipred|xpf)\b',*map(str,areas)]
content=subprocess.run(cmd2,capture_output=True,text=True,timeout=300)
paths=[l for l in content.stdout.splitlines() if not Path(l).is_relative_to(root)]
assets={'DiPred_XPF':{'search_roots':list(map(str,areas)),'name_candidates':names[:100],'text_candidates':paths[:100],'rg_return_codes':[files.returncode,content.returncode],'files_listed':len(files.stdout.splitlines()),'stderr_tail':(files.stderr+content.stderr)[-800:],'interpretation':'Unidentified private aliases and unindexed remote collections are outside this search.'}}
g=root.parent/'GFM-single-sr/v14_200khz_200ms'
with np.load(g/'data/sim/plan.npz') as d:
    assets['GFM_v14']={'plan_shapes':{k:d[k].shape for k in d},'unique_q11':len(np.unique(d['q11'],axis=0)),'manifest':json.loads((g/'DATASET_FREEZE.json').read_text()),'num_shards':len(list((g/'data/sim').glob('*.h5'))),'shard_bytes':sum(p.stat().st_size for p in (g/'data/sim').glob('*.h5')),'weights':[str(p.relative_to(g)) for p in (g/'experiments/surrogate').glob('*.npz')]}
with h5py.File(g/'data/sim/shard_00000_00050.h5') as f:assets['GFM_v14']['fields_shard0']={k:str(f[k].shape) for k in f}
assets['SPS']={'GFM_simulink':str(root.parent/'GFM-single-sr/simulink/sps_matching_gfm/single_matching_gfm_sps.slx'),'DAB_feature':str(home/'OLD-PRJ/DAB-PFMNN/dab-base/_shared/dab_data.py'),'both_exist':(root.parent/'GFM-single-sr/simulink/sps_matching_gfm/single_matching_gfm_sps.slx').is_file() and (home/'OLD-PRJ/DAB-PFMNN/dab-base/_shared/dab_data.py').is_file()}
real=root.parent/'REALPDE'
assets['RealPDE_kit']={}
for p in (real/'realpde_t2_starting_kit_v6/example_data/test_real').glob('*.h5'):
    with h5py.File(p) as f:
        ds={}
        f.visititems(lambda k,v: ds.update({k:str(v.shape)}) if isinstance(v,h5py.Dataset) else None)
        assets['RealPDE_kit'][p.name]=ds
assets['historical_partial_tar']={'bytes':(real/'data_release/train_real.tar.gz.part').stat().st_size,'first_member':'train_real/5025_0.h5','first_member_bytes':89025197,'read':'tarfile ReadError unexpected end of data'}
assets['compute']={'cpu_cgroup_quota':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),'python':platform.python_version(),'package_versions':{k:importlib.metadata.version(k) for k in ['numpy','scipy','scikit-learn','torch','numba','h5py','pyarrow']},'gpu_submitted':0,'qzcli_on_path':'old CLI rejects auth and res','qzcli_checked':'tools/qzcli_tool-v0.6.1/.venv/bin/qzcli --version = 0.6.1','qzcli_preflight':'auth status --check and res -u exit 1, platform connection SSL EOF. Additional direct connection preflight also failed. No job requested.'}
(root/'audit/local_assets.json').write_text(json.dumps(assets,indent=2,ensure_ascii=False)+'\n')
print(len(names),len(paths),files.returncode,content.returncode)
