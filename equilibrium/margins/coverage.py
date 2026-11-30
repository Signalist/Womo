"""Exact weighted interval coverage for a disjoint-defect tail."""
import numpy as np

class OrderedCover:
    def __init__(self,columns,n,source=-1):
        order = [v for v in range(n) if v!=source]
        ranks = {v:i for i,v in enumerate(order)}
        length = len(order)
        self.sole = np.zeros(len(columns),dtype=bool)
        # Row 0 means no previously selected point; other rows encode point+1.
        transition = np.zeros((length+1,length,len(columns)))
        for g,col in enumerate(columns):
            points = [ranks[int(v)] for v in col if v!=source]
            if not points:
                self.sole[g] = True
                continue
            lo,hi = points[0],points[-1]
            assert points==list(range(lo,hi+1))
            transition[:lo+1,lo:hi+1,g] = 1.
        self.transitions = transition
        self.forward = np.arange(length)[:,None]<np.arange(length)[None,:]
        self.source = source

    def value(self,mass,k,weak):
        gain = self.transitions@mass
        end = gain[0]
        previous = 0.
        for count in range(2,k+1):
            previous = end.max()
            end = np.max(np.where(self.forward,end[:,None]+gain[1:],-np.inf),axis=0)
        coverage = float(end.max())
        base = float(mass.sum()-(1-weak)*mass[self.sole].sum())
        if self.source>=0:
            coverage = max(coverage,previous+weak*mass[self.sole].sum())
        return base+(1/weak-1)*coverage/k
