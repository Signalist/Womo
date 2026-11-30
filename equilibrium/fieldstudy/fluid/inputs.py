import hashlib
import json
import os
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
SIBLINGS=Path(os.environ.get('WOMO_SIBLINGS',str(PROJECT.parent)))
OBSER=SIBLINGS/'womo-obser'
TRANS=SIBLINGS/'womo-trans'
CACHE=PROJECT/'.cache'/'fieldstudy'/'fluid'
REV='171ca0ef05e3ea13047f0c6d1fe31ec8fb561a38'


def digest(x):return hashlib.sha256(x).hexdigest()
def wake_entries():
    return json.loads((OBSER/'configs/icml/wake_windows.json').read_text())


def wake(case,clip):
    path=OBSER/'data/cylinder_wake/clips'/f"{case['re']}_{clip['start']}.npy"
    data=np.load(path,mmap_mode='r',allow_pickle=False)
    assert data.shape==(40,64,128,2) and data.dtype==np.float32
    for i,c in enumerate(('u','v')):
        assert digest(data[...,i].tobytes())==clip[c]['sha256']
    return data


def controls():
    return json.loads((HERE/'controlled_sources.json').read_text())


def rb_path(env):return TRANS/'continuation/runs/high_confirm'/f'ref_{env}.npz'
