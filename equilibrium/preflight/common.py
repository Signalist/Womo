import json
from pathlib import Path
import sys
import numpy as np
from propose import problem

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'resolution'))
from fixed import run_rows

REGIMES=('original','mild','zoned','mixed')
RATE=.5*1024**2


def setup(ny,seed,family,regime):
    cat,s,k=problem(ny,seed,family)
    a=cat.maps
    if regime=='mild':
        cat.maps=a**.15
    elif regime in ('zoned','mixed'):
        # On each mesh, model a material library piecewise constant on physical
        # zones. Align zones between the 24x12 and 48x24 grids.
        h=max(1,ny//6)
        grid=np.log(a).reshape(len(a),ny//h,h,2*ny//h,h)
        avg=grid.mean(axis=(2,4)).repeat(h,axis=1).repeat(h,axis=2)
        if regime=='mixed':
            mask=(np.indices((ny,2*ny))[1]//h+np.indices((ny,2*ny))[0]//h)%2==0
            avg=np.where(mask,avg,np.log(a).reshape(avg.shape))
        cat.maps=np.exp(avg.reshape(a.shape))
    elif regime!='original':
        raise ValueError(regime)
    return cat,s,k


def checked(row,values,truth,target):
    yes,lo,hi=row
    assert yes is not None and yes==(truth<=target)
    assert np.all(lo<=hi) and max(np.max(lo/values-1),np.max(1-hi/values))<2e-7


def read(name,folder=HERE):
    return json.loads((folder/(name+'.json')).read_text())
