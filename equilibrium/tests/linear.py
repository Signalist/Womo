from time import perf_counter
from pathlib import Path
import json
import numpy as np
from material import Catalogue,efficient_full
from validation import Validator
rows=[]
for ny in [12,24,32]:
    cat=Catalogue(ny,73560,rank=2,count=16,support=.75)
    x=np.random.default_rng(ny).uniform(.2,.8,cat.n)
    row={'ny':ny}
    for method in ['sparse','band','independent','assembly']:
        start=perf_counter()
        if method=='band':
            cat.enable_band()
        if method=='independent':
            v=Validator(ny,.75)
        if method in ['band','sparse']:
            active,y=efficient_full(cat,x,2)
        elif method=='independent':
            y=v.fast_values(cat.modulus(x)[0],cat.maps,cat.Z)
        else:
            y=v.values(cat.modulus(x)[0],cat.maps[:2],cat.Z)
        if method=='sparse':
            ref=y
        error=float(np.max(abs(y/ref[:len(y)]-1)))
        assert error<1e-9,(method,ny,error)
        row[method]=[perf_counter()-start,error,len(y)]
    rows.append(row)
print(rows)
Path('equilibrium/results/linear.json').write_text(json.dumps(rows,indent=1))
