"""Exact weighted interval coverage for a disjoint-defect tail."""
import numpy as np

class OrderedCover:
    def __init__(self,columns,n,source=-1):
        # Moving the source strip to the end keeps every effective footprint an interval.
        order = [v for v in range(n) if v!=source]
        if source>=0:
            order.append(source)
        ranks = {v:i for i,v in enumerate(order)}
        self.n = n
        self.weak_only = np.zeros(len(columns),dtype=bool)
        self.endpoints = np.empty(len(columns),dtype=int)
        for g,col in enumerate(columns):
            points = [ranks[int(v)] for v in col if v!=source]
            if not points:
                self.weak_only[g] = True
                points = [ranks[source]]
            lo,hi = points[0],points[-1]
            assert points==list(range(lo,hi+1))
            self.endpoints[g] = lo*n+hi
        self.forward = np.arange(n)[:,None]<np.arange(n)[None,:]

    def value(self,mass,k,weak):
        weight = np.where(self.weak_only,weak*mass,mass)
        hist = np.bincount(self.endpoints,weights=weight,minlength=self.n**2).reshape(self.n,self.n)
        # cumulative[i,j] contains intervals starting at/before i and ending at/after j.
        cumulative = hist.cumsum(axis=0)[:,::-1].cumsum(axis=1)[:,::-1]
        one = cumulative.diagonal()
        gain = np.where(self.forward,one[None,:]-cumulative,-np.inf)
        end = one
        for _ in range(1,k):
            end = np.max(end[:,None]+gain,axis=0)
        return float(weight.sum()+(1/weak-1)*end.max()/k)
