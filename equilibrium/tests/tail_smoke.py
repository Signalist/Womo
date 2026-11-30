from pathlib import Path
from time import perf_counter,process_time
import json
import numpy as np
from material import Catalogue,exhaustive
from oracle import evaluate
from elasticity import oc

rows=[]
start,cpu=perf_counter(),process_time()
for seed in range(71000,71008):
    c=Catalogue(12,seed)
    x=np.full(c.n,c.sys.volume)
    for _ in range(5):
        s=c.direct(x,-1)
        x=oc(c.sys.mesh,x,s.grad)
    for stage in range(2):
        k=1+2*(seed%2)
        t=perf_counter()
        val,g,active,truth=exhaustive(c,x,k)
        te=perf_counter()-t
        methods={}
        for kind in ['nominal','cuts','mixed']:
            t=perf_counter()
            j,d,found,info=evaluate(c,x,k,kind,cache=() if stage==0 else saved[kind])
            sec=perf_counter()-t
            y=np.array([a.value for a in truth])
            assert np.all(y<=np.array(info['upper'])*(1+1e-8)) and np.all(y>=np.array(info['lower'])*(1-1e-8))
            assert [a.index for a in found]==[a.index for a in active]
            assert np.allclose(g,d,rtol=1e-7,atol=1e-9)
            methods[kind]=dict(count=len(info['evaluated'])+(stage==0),wall=sec,bound_s=info['bounds_s'])
            if stage==0:
                if kind=='nominal': saved={}
                saved[kind]=found
        rows.append(dict(seed=seed,stage=stage,k=k,enum_s=te,methods=methods))
        x=oc(c.sys.mesh,x,g)
out=dict(rows=rows,wall=perf_counter()-start,cpu=process_time()-cpu)
Path('equilibrium/results/tail_smoke.json').write_text(json.dumps(out,indent=2))
for n in ['nominal','cuts','mixed']:
    print(n,'mean FEA',np.mean([r['methods'][n]['count'] for r in rows]),'speedup',sum(r['enum_s'] for r in rows)/sum(r['methods'][n]['wall'] for r in rows))
print('OK',out['wall'])
