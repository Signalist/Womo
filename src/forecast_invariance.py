"""Prove constancy on all booked answers, or return two finite counterexamples."""
from itertools import combinations, product

import numpy as np

from act5_acquisition import DESIGN, contributions, endpoints, missing_floor


def score_at_vertices(menu, provisional):
    distances = abs(menu[:,:,None]-menu[:,None,:])
    return contributions(distances[..., [provisional]]-distances, DESIGN)


def pairwise_upper(values):
    # Indices after summation are action, comparison action, and both worst rivals.
    differences = values[:,:,:,None,:,None] - values[:,:,None,:,None,:]
    return differences.max(axis=1).sum(axis=0)


def upper_margin(fixed, upper, action):
    constants = fixed[:,None,:,None]-fixed[None,:,None,:]
    advantage = (constants[:,action]+upper[:,action]).min(axis=1).max(axis=1)
    others = np.arange(len(fixed))!=action
    can_win = (advantage>0) | ((advantage==0)&(np.arange(len(fixed))<action))
    return -int(advantage[others].max()), not np.any(can_win[others])


def winners(scores):
    return scores.min(axis=-1).argmax(axis=-1)


class Schedule:
    def __init__(self, menu, provisional, *, allow_missing=False):
        """menu is native unit x scalar x model in the compulsory verification order."""
        self.menu = menu
        self.provisional = provisional
        self.allow_missing = allow_missing
        self.vertices = score_at_vertices(menu.reshape(-1,menu.shape[-1]),provisional).reshape(
            *menu.shape,menu.shape[-1],menu.shape[-1])
        self.floor = missing_floor(endpoints(menu,provisional),DESIGN)
        upper = np.stack([pairwise_upper(v) for v in self.vertices])
        coherent = self.vertices.sum(axis=1)
        if allow_missing:
            miss = self.floor
            upper = np.maximum(upper,miss[:,:,None,:,None]-miss[:,None,:,None,:])
            coherent = np.concatenate((coherent,miss[:,None]),axis=1)
        self.upper = self.suffix_sums(upper)
        self.coherent = self.suffix_sums(coherent)
        self.missing_floor = self.suffix_sums(self.floor)

    @staticmethod
    def suffix_sums(v):
        return np.concatenate((v[::-1].cumsum(axis=0)[::-1],np.zeros_like(v[:1])))

    def measured(self,index,reply):
        if reply is None:
            if not self.allow_missing:
                raise ValueError("Unexpected missing unit")
            return self.floor[index]
        losses = abs(self.menu[index]-reply[:,None]).sum(axis=0)
        return contributions(losses[self.provisional]-losses,DESIGN)

    def screen(self,base,index):
        labels = winners(base+self.coherent[index])
        variable = np.any(labels!=labels[0])
        action = int(labels[0])
        if variable:
            return None
        _,proven = upper_margin(base,self.upper[index],action)
        return action if proven else None

    def certificate(self,base,index, *, enumerate_limit=30000):
        """Return state and witnesses. An inconclusive upper bound alone never proves variability."""
        menu = self.menu[index:]
        n,channels,k = menu.shape
        labels = winners(base+self.coherent[index])
        ref = int(labels[0])
        for code,winner in enumerate(labels[1:],1):
            if winner!=ref:
                return "variable",(0,code)
        _,proven = upper_margin(base,self.upper[index],ref)
        if proven or not n:
            return "invariant",()

        raw=self.vertices[index:].reshape(n*channels,k,k,k)
        ids=np.arange(len(raw))
        # Search the finite product from the coherent replies. Every witness is re-evaluated.
        for challenger in range(k):
            if challenger==ref:
                continue
            for initial in range(k):
                order=np.full(len(raw),initial)
                scores=base+raw[ids,order].sum(axis=0)
                for _ in range(3):
                    changed=False
                    for i in ids:
                        trial=scores-raw[i,order[i]]+raw[i]
                        h=trial.min(axis=-1)
                        diff=h[:,challenger]-h[:,ref]
                        best=int(diff.argmax())
                        if diff[best]>diff[order[i]]:
                            changed=True
                            order[i]=best
                            scores=trial[best]
                    if winners(scores)!=ref:
                        assert winners(base+raw[ids,order].sum(axis=0))!=ref
                        return "variable",(0,"".join(map(str,order)))
                    if not changed:
                        break

        # In small panels exhaust every native-unit outcome, including a single missing symbol.
        per_unit=k**channels+int(self.allow_missing)
        if per_unit**n>enumerate_limit:
            if not self.allow_missing:
                return self.weighted_certificate(base,raw,ref)
            return "unresolved",()
        patterns=np.array(list(product(range(k),repeat=channels)))
        catalog=[]
        for r in range(n):
            scores=self.vertices[index+r,np.arange(channels),patterns].sum(axis=1)
            if self.allow_missing:
                scores=np.concatenate((scores,self.floor[index+r,None]),axis=0)
            catalog.append(scores)
        choices=np.array(list(product(range(per_unit),repeat=n)))
        total=base+sum(v[choices[:,i]] for i,v in enumerate(catalog))
        changed=np.flatnonzero(winners(total)!=ref)
        if len(changed):
            tokens=[("m" if code==len(patterns) else "".join(map(str,patterns[code])))
                    for code in choices[changed[0]]]
            return "variable",(0,"/".join(tokens))
        return "invariant",()

    @staticmethod
    def weighted_certificate(base, values, reference):
        """Offline proof for a hard sign: a minimum is at most any convex average."""
        k=len(base)
        ids=np.arange(len(values))
        unresolved=False
        # With the recorded voltage scales, every below expression fits int64.
        scale=(2*int(abs(base).max())+2*len(values)*int(abs(values).max()))*32
        if scale>=np.iinfo(np.int64).max:
            values=values.astype(object)
            base=base.astype(object)
        for a in range(k):
            if a==reference:
                continue
            for ell in range(k):
                c=base[a]-base[reference,ell]
                local=values[:,:,a,:]-values[:,:,reference,ell,None]
                def excludes(x):
                    return x<0 or (x==0 and a>reference)
                if excludes((c+local.max(axis=1).sum(axis=0)).min()):
                    continue
                proved=False
                for u,v in combinations(range(k),2):
                    for weight in range(1,32):
                        mixed=(32-weight)*local[:,:,u]+weight*local[:,:,v]
                        upper=(32-weight)*c[u]+weight*c[v]+mixed.max(axis=1).sum()
                        if excludes(upper):
                            proved=True
                            break
                        labels=mixed.argmax(axis=1)
                        if winners(base+values[ids,labels].sum(axis=0))!=reference:
                            return "variable",(0,"".join(map(str,labels)))
                    if proved:
                        break
                if not proved:
                    unresolved=True
        return ("unresolved" if unresolved else "invariant"),()
