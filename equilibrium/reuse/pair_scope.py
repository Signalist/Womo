"""Check whether the original regional observations reduce to one energy exchange."""
import csv
from functools import reduce
from math import gcd
import sys
from time import process_time

import numpy as np

from affine_transfer import cases
from local import COLS, M
from read_one import MENU, condition


def reduced_basis(vectors):
    pivots={}
    for v in vectors:
        w=list(v)
        for j,basis in sorted(pivots.items()):
            if w[j]:
                w=[basis[j]*x-w[j]*y for x,y in zip(w,basis,strict=True)]
                divisor=reduce(gcd,w,0)
                if divisor>1:
                    w=[x//divisor for x in w]
        j=next((j for j,x in enumerate(w) if x),None)
        if j is not None:
            pivots[j]=w
    return list(pivots.values())


def audit(row,idx):
    # gap[i,j] is the sharp minimum of y_i-y_j on the original coarse simplex.
    b=np.array(row['background'],np.int64)
    gap=b[:,None]-b[None,:]
    inc=np.array([[int(j in (c,c+1)) for j in range(M)] for c in range(M-1)])
    for m,cols in zip(row['mass'],COLS,strict=True):
        a=inc[list(cols)]
        gap+=int(m)*np.min(a[:,:,None]-a[:,None,:],axis=0)
    live=np.flatnonzero(np.sum(gap>0,axis=0)<2)
    g,c=MENU[idx]
    q=row['mass'][g]
    assert q>0
    sub=condition(row,(g,c),0)
    differences=[]
    variable=False
    for i,(mass,cols) in enumerate(zip(sub['mass'],sub['columns'],strict=True)):
        if not mass:
            continue
        shapes={tuple(map(int,inc[j,live])) for j in cols}
        minimal=sorted(a for a in shapes if not any(b!=a and all(v<=w for v,w in zip(b,a,strict=True))
                                                   for b in shapes))
        if i==g and len(minimal)>1:
            variable=True
        differences.extend(tuple(v-w for v,w in zip(a,minimal[0],strict=True)) for a in minimal[1:])
    basis=reduced_basis(differences)
    if not basis:
        kind='fixed'
    elif len(basis)>1:
        kind='higher_rank'
    else:
        v=[x for x in basis[0] if x]
        kind='single_exchange' if len(v)==2 and sum(v)==0 else 'other_line'
    return len(live),len(basis),kind,int(variable),','.join(map(str,live))


def main():
    start=process_time()
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(('panel','source','record','read','potential_top2','rank','kind',
                'read_group_has_residual_freedom','member_indices'))
    n=0
    for panel,source,i,idx,row in cases():
        w.writerow((panel,source,i,idx,*audit(row,idx)))
        n+=1
    assert n==64 and process_time()-start<30


if __name__=='__main__':
    main()
