"""Measure a single deployment from an empty JIT cache using the same saved input."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

if len(sys.argv)>1:
    import numpy as np
    from audit import select
    values=np.load(sys.argv[2])
    measurements=[]
    for _ in range(11):
        tic=perf_counter()
        select(values['u'],values['targets'],3,sys.argv[1])
        measurements.append(1000*(perf_counter()-tic))
    print(json.dumps(dict(first_ms=measurements[0],resident_median_ms=np.median(measurements[1:]))))
else:
    import numpy as np
    from common import goal
    with TemporaryDirectory() as directory,open('startup.csv','x') as f:
        u,t,_=goal(650100,'burgers',3)
        path=Path(directory)/'input.npz'
        np.savez(path,u=u,targets=t[:3])
        writer=None
        for m in ['proposal','old_fd','exact','reuse','coarse']:
            env=dict(os.environ,NUMBA_CACHE_DIR=str(Path(directory)/m))
            tic=perf_counter()
            raw=subprocess.check_output([sys.executable,__file__,m,str(path)],env=env,text=True)
            row=dict(method=m,process_total_ms=1000*(perf_counter()-tic),**json.loads(raw))
            if writer is None:writer=csv.DictWriter(f,row);writer.writeheader()
            writer.writerow(row)
            print(row,flush=True)

