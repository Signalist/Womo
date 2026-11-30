"""Independent assembly and distributed quadrature for the four mechanical ports."""
import numpy as np
from skfem import MeshQuad,Basis,ElementVector,ElementQuad1,asm
from scipy.sparse.linalg import splu
from reference import elastic


class Validator:
    def __init__(self,ny,support):
        nx=2*ny
        mesh=MeshQuad.init_tensor(np.linspace(0,2,nx+1),np.linspace(0,1,ny+1))
        self.basis=Basis(mesh,ElementVector(ElementQuad1()),intorder=3)
        mid=mesh.p[:,mesh.t].mean(axis=1)
        self.cell=(mid[1]*ny).astype(int)*nx+(mid[0]*ny).astype(int)
        fixed=mesh.nodes_satisfying(lambda x: np.isclose(x[0],0)&(x[1]<=support+1e-12))
        self.free=np.setdiff1d(np.arange(self.basis.N),self.basis.nodal_dofs[:,fixed])
        self.ports=np.zeros((self.basis.N,4))
        for col,(axis,pos,center,d,amp) in enumerate([(0,2,.8,1,-1),(0,2,.22,0,1),(1,1,.45,1,-1),(1,0,.68,0,1)]):
            nodes=np.flatnonzero(np.isclose(mesh.p[axis],pos))
            nodes=nodes[np.argsort(mesh.p[1-axis,nodes])]
            coord=mesh.p[1-axis,nodes]
            length=coord[-1]
            a,b=length*max(0,center-.125),length*min(1,center+.125)
            for j,(n0,n1) in enumerate(zip(nodes,nodes[1:])):
                lo,hi=max(coord[j],a),min(coord[j+1],b)
                if lo<hi:
                    t=((lo+hi)/2-coord[j])/(coord[j+1]-coord[j])
                    self.ports[self.basis.nodal_dofs[d,[n0,n1]],col]+=amp*(hi-lo)/(b-a)*np.array([1-t,t])

    def values(self,rho,maps,Z):
        f=(self.ports@Z)[self.free]
        base=1e-9+(1-1e-9)*rho**3
        js=[]
        for mat in maps:
            K=asm(elastic,self.basis,young=(mat*base)[self.cell,None])
            u=splu(K[self.free][:,self.free].tocsc()).solve(f)
            js.append(float(np.sum(f*u)))
        return np.array(js)

    def prepare(self):
        """Cache quadrature coefficients assembled by scikit-fem, and its CSC pattern."""
        from scipy.sparse import csc_matrix
        obj=elastic.coo_data(self.basis,young=1.)
        index=np.full(self.basis.N,-1)
        n=len(self.free)
        index[self.free]=np.arange(n)
        row,col=index[obj.indices]
        mask=(row>=0)&(col>=0)
        keys,scatter=np.unique(col[mask]*n+row[mask],return_inverse=True)
        elem=np.tile(self.cell,len(obj.data)//len(self.cell))
        self.assembly=(scatter,obj.data[mask],elem[mask],(keys%n).astype('i'),
                       np.r_[0,np.cumsum(np.bincount(keys//n,minlength=n))].astype('i'))

    def fast_values(self,rho,maps,Z):
        from scipy.sparse import csc_matrix
        if not hasattr(self,'assembly'):
            self.prepare()
        scatter,coeff,cells,indices,ptr=self.assembly
        base=1e-9+(1-1e-9)*rho**3
        f=(self.ports@Z)[self.free]
        out=[]
        for mat in maps:
            data=np.bincount(scatter,coeff*(mat*base)[cells])
            K=csc_matrix((data,indices,ptr),shape=(len(self.free),)*2)
            lu=splu(K,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,options={'SymmetricMode':True})
            out.append(float(np.sum(f*lu.solve(f))))
        return np.array(out)

    def band_values(self,rho,maps,Z):
        """Independent skfem quadrature, nodal numbering, traction and band assembly."""
        from scipy.linalg import cholesky_banded,cho_solve_banded
        if not hasattr(self,'band_assembly'):
            obj=elastic.coo_data(self.basis,young=1.)
            index=np.full(self.basis.N,-1)
            n=len(self.free)
            index[self.free]=np.arange(n)
            row,col=index[obj.indices]
            keep=(col>=0)&(row>=col)
            row,col=row[keep],col[keep]
            width=int(max(row-col))+1
            cells=np.tile(self.cell,len(obj.data)//len(self.cell))[keep]
            self.band_assembly=(cells,obj.data[keep],col*width+row-col,width,n)
        cells,coeff,keys,width,n=self.band_assembly
        f=(self.ports@Z)[self.free]
        values=[]
        base=1e-9+(1-1e-9)*rho**3
        for mat in maps:
            ab=np.bincount(keys,coeff*(mat*base)[cells],minlength=n*width).reshape((width,n),order='F')
            c=cholesky_banded(ab,lower=True,check_finite=False,overwrite_ab=True)
            values.append(float(np.sum(f*cho_solve_banded((c,True),f,check_finite=False))))
        return np.array(values)
