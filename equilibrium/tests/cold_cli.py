import json,subprocess,sys
from pathlib import Path
from time import perf_counter
import numpy as np
from holdout import ROOT,dataset
rows=[]
rng=np.random.default_rng(83001)
for seed in range(82000,82008):
    data=json.loads((ROOT/f'{seed}.json').read_text())
    for mode in rng.permutation(['direct','prepared','cold']):
        cmd=[sys.executable,'equilibrium/risk/deploy.py','--seed',str(seed),'--family',dataset(seed-82000),'--target',str(data['target']),
             '--judge','direct' if mode=='direct' else 'transport']
        if mode=='prepared':
            cmd+=['--mesh-table','equilibrium/results/mesh_constants.json']
        begin=perf_counter()
        proc=subprocess.run(cmd,capture_output=True,text=True,check=True)
        wall=perf_counter()-begin
        row=json.loads(proc.stdout)
        row.update(process_wall=wall,mode=mode)
        rows.append(row)
    print(seed,flush=True)
Path('equilibrium/results/cold_cli.json').write_text(json.dumps(rows,indent=1))
