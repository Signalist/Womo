"""Reusable column ordering and compact symmetric band assembly for a Q4 strip."""
import numpy as np
from scipy.linalg import cholesky_banded,cho_solve_banded


class Banded:
    def __init__(self,dofs,ke,free,ndof,order):
        self.free=order[np.isin(order,free)]
        index=np.full(ndof,-1)
        index[self.free]=np.arange(len(free))
        local=index[dofs]
        i,j=np.broadcast_arrays(local[:,:,None],local[:,None,:])
        mask=(j>=0)&(i>=j)
        self.width=int(np.max(i[mask]-j[mask]))+1
        self.shape=(self.width,len(free))
        self.slots=j[mask]*self.width+i[mask]-j[mask]
        slots=np.flatnonzero(mask)
        self.element=slots//64
        self.coeff=ke.ravel()[slots%64]
        self.ndof=ndof

    def solve(self,young,force):
        matrix=np.bincount(self.slots,self.coeff*young[self.element],minlength=np.prod(self.shape)).reshape(self.shape,order='F')
        chol=cholesky_banded(matrix,lower=True,check_finite=False,overwrite_ab=True)
        u=np.zeros_like(force)
        u[self.free]=cho_solve_banded((chol,True),force[self.free],check_finite=False)
        return u
