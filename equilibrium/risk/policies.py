"""Costed scenario policies for the same filtered OC update."""
import numpy as np
from material import efficient_full
from energy import tail


class Policy:
    def __init__(self,kind,k):
        self.kind=kind
        self.k=k
        self.mem=[]
        self.basis=[]
        self.load_products=[]
        self.winners=[]
        self.nstep=0
        self.labels=None

    def reduced(self,cat,x):
        # Galerkin trial subspace of up to eight exact displacement snapshots.
        # Store their element strains and external work against every load.
        if not self.basis:
            state=cat.direct(x,-1)
            self.extend([state])
        _,base=cat.modulus(x)
        phi=np.stack(self.basis,axis=2)
        gram=np.einsum('eia,eib->eab',phi,phi)
        size=len(self.basis)
        batch=((cat.maps*base)@gram.reshape(cat.n,-1)).reshape(-1,size,size)
        eig,V=np.linalg.eigh(batch)
        loads=np.stack(self.load_products)
        coeff=np.einsum('nab,ar->nbr',V,loads)
        kept=eig>np.maximum(eig[:,-1:],1e-30)*1e-10
        values=np.sum((coeff**2).sum(axis=2)*np.divide(1.,eig,out=np.zeros_like(eig),where=kept),axis=1)
        return np.argsort(-values,kind='stable')[:self.k]

    def extend(self,states):
        for state in states:
            # f_i^T u_j in the common port load space is given by symmetric
            # bilinear element energy at this state's generating modulus.
            cross=np.einsum('eia,eib->ab',state.strain,state.flux)
            for j in range(len(cross)):
                self.basis.append(state.strain[:,:,j])
                self.load_products.append(cross[j])
        self.basis=self.basis[-8:]
        self.load_products=self.load_products[-8:]

    def run(self,cat,x):
        kind,k=self.kind,self.k
        nsolve=cat.solves
        if kind in ('transport','static','history','cold'):
            v,g,active,mem,diag=tail(cat,x,k,self.mem if kind!='cold' else (),variant=kind)
            self.mem=mem
            return v,g,[w.state.index for w in active],diag['ambiguous']
        if kind=='full' or (kind in ('working','learn') and self.nstep%8==0):
            active,self.labels=efficient_full(cat,x,k)
            self.winners=[w.index for w in active]
            if kind=='learn':
                # Online ridge in log-modulus coordinates, re-fitted from
                # actual ensemble labels after each periodic exact refresh.
                logmap=np.log(cat.maps)
                if not hasattr(self,'features'):
                    _,s,V=np.linalg.svd(logmap,full_matrices=False)
                    z=logmap@V[:min(12,np.sum(s>s[0]*1e-9))].T
                    z/=np.maximum(np.std(z,axis=0),1e-10)
                    a,b=np.triu_indices(z.shape[1])
                    self.features=np.column_stack([np.ones(len(z)),z,z[:,a]*z[:,b]])
                    self.cov=np.linalg.inv(self.features.T@self.features+.1*np.eye(self.features.shape[1]))
                self.theta=self.cov@(self.features.T@np.log(self.labels))
                self.online_cov=self.cov*10.
        else:
            if kind=='working':
                ids=self.winners
            elif kind=='learn':
                ids=np.argsort(-(self.features@self.theta))[:k]
            elif kind=='galerkin':
                ids=self.reduced(cat,x)
            else:
                raise ValueError(kind)
            active=[cat.direct(x,int(i)) for i in ids]
            if kind=='learn':
                A=self.features[ids]
                gain=np.linalg.solve(.05*np.eye(k)+A@self.online_cov@A.T,A@self.online_cov).T
                self.theta+=gain@(np.log([s.value for s in active])-A@self.theta)
                self.online_cov-=gain@A@self.online_cov
        if kind=='galerkin':
            self.extend(active)
        self.last_active=active
        self.nstep+=1
        return np.mean([s.value for s in active]),np.mean([s.grad for s in active],axis=0),[s.index for s in active],False
