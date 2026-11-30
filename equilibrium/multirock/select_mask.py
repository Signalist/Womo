"""Lock two fixed error-tolerant masks without access to external core data."""
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'margins'))
from service import material_at,volume,THRESHOLDS
from model import POSITIONS, darcy, read_codes

def main():
    start=perf_counter()
    data=json.loads((HERE.parent/'margins/service.json').read_text())
    raw={c:volume(c) for c in ('berea','bei')}
    cost=np.zeros((len(POSITIONS),2),int)
    for r in data['rows']:
        a,meta=material_at(raw[r['core']],r['core'],r['section'])
        assert meta['sha256']==r['sha256']
        scale,en=darcy.solve(a)
        codes=read_codes(en,scale)
        collide=abs(codes[:,:,None]-codes[:,None,:])<=200
        risks=np.max(r['scores'],axis=1)
        for target in THRESHOLDS:
            yes=risks<=target
            cost[:,0]+=(collide & (yes[:,None]!=yes[None,:])).any(axis=-1).sum(axis=-1)
        cost[:,1]+=(collide & ~np.eye(8,dtype=bool)).any(axis=-1).sum(axis=-1)
    chosen=cost.argmin(axis=0).tolist()
    record=dict(decision=chosen[0],identity=chosen[1],cells=[POSITIONS[i] for i in chosen],
                objectives=cost.tolist(),extra_nominals=len(data['rows']),training_s=perf_counter()-start)
    (HERE/'selection.json').write_text(json.dumps(record,separators=(',',':'))+'\n')
    print(chosen,[cost[i].tolist() for i in chosen])
if __name__=='__main__':
    main()
