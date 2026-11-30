from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from world import generate,SYSTEMS
from batch import work

if __name__=='__main__':
    for s in SYSTEMS:
        dest=Path(f'data/{s}_adapter.npz')
        if not dest.exists():np.savez(dest,**generate(s,np.arange(85000,85128),128,12))
    cfg=json.load(open('configs/selected.json'))
    jobs=[(s,'adapter',m,seed,cfg[s].get(m,{})) for s in SYSTEMS for m in ('joint','hip','gru') for seed in ((0,) if m=='joint' else (11,17,23,37,41))]
    with ProcessPoolExecutor(4) as pool:list(pool.map(work,jobs))
