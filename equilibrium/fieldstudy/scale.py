"""Native-thickness transport without coarsening or a conductive floor."""
import json
from time import perf_counter,process_time
import numpy as np
from scipy.ndimage import label
from scipy import sparse
from scipy.sparse.linalg import spsolve
from voxel_reference import effective
from volumes import HERE,NAMES,PROPERTIES,volume


def pillar(a,name):
    k=np.take(PROPERTIES[name],a)
    nz,ny,nx=k.shape
    component,_=label(k>0)
    spanning=np.intersect1d(component[0],component[-1])
    keep=np.isin(component,spanning[spanning>0])
    if not np.any(keep):return 0.
    k[~keep]=0.
    ids=np.full(k.shape,-1,dtype=int)
    interior=keep.copy()
    interior[[0,-1]]=False
    count=int(interior.sum())
    ids[interior]=np.arange(count)
    row,col,values=[],[],[]
    diag=np.zeros(count)
    rhs=np.zeros(count)
    for ax in range(3):
        kval=np.moveaxis(k,ax,0)
        edges=(kval[:-1]>0)&(kval[1:]>0)
        lft,rit=kval[:-1][edges],kval[1:][edges]
        g=2/(1/lft+1/rit)
        index=np.moveaxis(ids,ax,0)
        ii,jj=index[:-1][edges],index[1:][edges]
        for v in [ii,jj]:
            eligible=v>=0
            diag+=np.bincount(v[eligible],g[eligible],minlength=count)
        good=(ii>=0)&(jj>=0)
        row.extend((ii[good],jj[good]))
        col.extend((jj[good],ii[good]))
        values.extend((-g[good],-g[good]))
        if ax==0:
            last=edges[-1]
            z=kval[-2][last]
            end=kval[-1][last]
            rhs[index[-2][last]]=2/(1/z+1/end)
    lhs=sparse.coo_matrix((np.concatenate(values),(np.concatenate(row),np.concatenate(col))),shape=(count,count)).tocsr()
    lhs+=sparse.diags(diag)
    x=spsolve(lhs,rhs)
    result=np.sum(rhs*(1-x))*(nz-1)/(ny*nx)
    if not np.isfinite(result) or result<0:raise ArithmeticError(result)
    return float(result)


def run():
    rows={}
    for name in NAMES:
        a=volume(name)
        s=np.array(a.shape)
        center=s//2
        cube=a[tuple(slice(i-32,i+32) for i in center)]
        thin=a[:,center[1]-16:center[1]+16,center[2]-16:center[2]+16]
        start,cpu=perf_counter(),process_time()
        c=effective(cube,name)
        value=pillar(thin,name)
        rows[name]=dict(cube64=c,pillar=value,shape=list(thin.shape),
                        seconds=perf_counter()-start,cpu=process_time()-cpu)
        (HERE/'scale.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(name,c,value,flush=True)


if __name__=='__main__':run()
