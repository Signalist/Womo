"""Replay two prespecified random development starts in round-robin order."""
import json
from pathlib import Path
import numpy as np
from study import save_json

rows=[]
for path in sorted(Path('runs/dev').glob('*.json')):
    row=json.loads(path.read_text())
    b=row['branch']
    names=['random','random2']
    dt=row['mesh_s']+sum(b[n]['setup'] for n in names)
    with np.load(path.with_suffix('.npz')) as trace:
        hit=False
        for j in range(36):
            n=names[j%2]
            it=j//2
            times=trace[n+'_t']
            dt+=times[it]-(times[it-1] if it else 0)
            if trace[n+'_valid'][it] and trace[n+'_J'][it]<=row['threshold']:
                assert b[n]['hit'] and b[n]['n']==it+1
                hit=True
                break
        dt+=row['ref_setup']+b[n]['verify']
        rows.append(dict(seed=row['seed'],hit=bool(hit),fine_restricted=j+2 if hit else 37,
                         raw_elapsed_s=dt,time_restricted=min(.1,dt) if hit else .1))
save_json('results/dev_multistart.json',rows)
print('cases',len(rows),'hit',sum(r['hit'] for r in rows),'restricted fine',np.mean([r['fine_restricted'] for r in rows]),
      'restricted ms',1000*np.mean([r['time_restricted'] for r in rows]))
