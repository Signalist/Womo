"""Conservative two-terminal resistor/heat network on native micro-CT voxels."""
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph,linalg
from volumes import PROPERTIES


class Transport:
    def __init__(self,n):
        self.n=n
        self.scale=(n-1)/n**2
        cells=np.arange(n**3).reshape(n,n,n)
        nodes=cells.copy()
        nodes[1:-1]=np.arange((n-2)*n*n).reshape(n-2,n,n)+2
        nodes[0]=0
        nodes[-1]=1
        # Node 0 is the zero-potential plate, node 1 the unit-potential plate.
        self.nodes=nodes.max()+1
        a,b=[],[]
        for axis in range(3):
            pair=np.moveaxis(cells,axis,0)
            a.extend(pair[:-1].ravel())
            b.extend(pair[1:].ravel())
        a,b=np.array(a),np.array(b)
        use=nodes.ravel()[a]!=nodes.ravel()[b]
        self.a,self.b=a[use],b[use]
        self.i,self.j=nodes.ravel()[self.a],nodes.ravel()[self.b]
        self.row=np.r_[self.i,self.j]
        self.col=np.r_[self.j,self.i]

    def materials(self,images,name):
        coeff=np.take(PROPERTIES[name],images.reshape(len(images),-1))
        a,b=coeff[:,self.a],coeff[:,self.b]
        return np.divide(2*a*b,a+b,out=np.zeros_like(a),where=a+b>0)

    def adjacency(self,g):
        adj=sparse.csr_matrix((np.r_[g,g],(self.row,self.col)),shape=(self.nodes,self.nodes))
        adj.eliminate_zeros()
        return adj

    def solve(self,g):
        adj=self.adjacency(g)
        order=csgraph.breadth_first_order(adj,1,directed=False,return_predecessors=False)
        v=np.zeros(self.nodes)
        v[1]=1.
        if 0 not in order:
            v[order]=1.
            return v
        inner=np.sort(order[order>=2])
        degree=np.asarray(adj.sum(1)).ravel()[inner]
        lhs=sparse.diags(degree,format='csr')-adj[inner][:,inner]
        rhs=adj[inner,1].toarray().ravel()
        v[inner],exitcode=linalg.cg(lhs,rhs,rtol=2e-11,atol=0.,M=sparse.diags(1/degree,format='csr'),
                                    maxiter=4000)
        if exitcode!=0:
            v[inner]=linalg.spsolve(lhs,rhs)
        return v

    def brackets(self,v,g,library):
        dv=v[self.i]-v[self.j]
        upper=(library@(dv*dv))*self.scale
        raw=g*dv
        current=raw[self.i==1].sum()-raw[self.j==1].sum()
        lower=np.zeros(len(library))
        if current>0:
            flow=raw/current
            # Repair the tiny CG residual with a feasible tree flow. Only the
            # conducting graph of the source participates in this correction.
            order,parents=csgraph.breadth_first_order(self.adjacency(g),0,directed=False)
            error=np.bincount(self.j,flow,minlength=self.nodes)-np.bincount(self.i,flow,minlength=self.nodes)
            error[0]-=1.
            error[1]+=1.
            children=order[1:]
            parent=parents[children]
            # One sparse triangular solve accumulates subtree residuals.
            pos=np.empty(self.nodes,dtype=int)
            pos[order]=np.arange(len(order))
            tree=sparse.eye(len(order),format='csr')-sparse.csr_matrix(
                (np.ones(len(children)),(pos[parent],pos[children])),shape=(len(order),len(order)))
            subtree=linalg.spsolve_triangular(tree,error[order],lower=False,unit_diagonal=True)
            # Every active edge has a unique pair of terminal-contracted endpoints.
            parent_is_j=(parents[self.i]==self.j)&(g>0)
            parent_is_i=(parents[self.j]==self.i)&(g>0)
            flow[parent_is_j]+=subtree[pos[self.i[parent_is_j]]]
            flow[parent_is_i]-=subtree[pos[self.j[parent_is_i]]]
            balance=np.bincount(self.i,flow,minlength=self.nodes)-np.bincount(self.j,flow,minlength=self.nodes)
            balance[1]-=1.
            balance[0]+=1.
            if np.linalg.norm(balance,1)>5e-10:
                raise ArithmeticError('Unbalanced certificate flow')
            alive=flow!=0.
            eligible=(library[:,alive]>0).all(axis=1)
            lower[eligible]=self.scale/( (1/library[eligible][:,alive])@(flow[alive]**2) )
        return np.maximum(0.,lower*(1-2e-8)-1e-12),upper*(1+2e-8)+1e-12
