import json
from time import perf_counter,process_time
import numpy as np
from voxel_reference import effective
from volumes import HERE,NAMES,volume,tickets,masks


def risk(values,name):
    ordered=np.sort(values)
    return float(ordered[-2:].mean() if name=='fiber' else ordered[:2].mean())


def accepted(value,name,threshold):
    return bool(value<=threshold if name=='fiber' else value>=threshold)


def run(destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    rows=json.loads(destination.read_text()) if destination.exists() else {}
    pilot=json.loads((HERE/'pilot.json').read_text())
    for name in NAMES:
        if name in rows:continue
        a=volume(name)
        start,cpu=perf_counter(),process_time()
        data=[]
        for origin in tickets(name,a.shape)[4:28]:
            scores=[effective(cube,name) for cube in masks(a,origin,20)]
            z,y,x=origin
            parent=effective(a[z:z+40,y:y+40,x:x+40],name)
            t=pilot[name]['threshold']
            val=risk(scores,name)
            data.append(dict(origin=origin,scores=scores,parent=parent,adverse=val,threshold=t,
                             accept=accepted(val,name,t)))
        rows[name]=dict(rows=data,seconds=perf_counter()-start,cpu=process_time()-cpu)
        temp=destination.with_suffix('.tmp')
        temp.write_text(json.dumps(rows,indent=2)+'\n')
        temp.replace(destination)
        print(name,len(data),flush=True)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=HERE/'audit.json')
    run(parser.parse_args().output)
