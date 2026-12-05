"""Independently evaluate every subset at all scalar breakpoints and recover a budget-feasible witness."""
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256

import numpy as np


def subset_table(data, incumbents, share):
    free, z, hidden, truth = data
    num, den = share.as_integer_ratio()
    n,m,_ = hidden.shape
    rows = np.arange(n)
    def contrasts(loss):
        # The last axis is model; the target axis can be an actual value or any forecast breakpoint.
        index = incumbents.reshape((n,)+(1,)*(loss.ndim-1))
        gains = np.take_along_axis(loss,index,axis=-1)-loss
        return den*gains[...,None]-num*gains[...,None,:]
    public = contrasts(abs(free-z[:,:,None])).sum(axis=1)
    paid = contrasts(abs(hidden-truth[:,:,None]))
    worst = contrasts(abs(hidden[:,:,:,None]-hidden[:,:,None,:])).min(axis=2)
    current = public+worst.sum(axis=1)
    increase = paid-worst
    profiles = np.empty((n,m+1),dtype=object)
    best_masks = np.zeros((n,m+1),int)
    best_actions = np.zeros((n,m+1),int)
    filled = set()
    previous = 0
    for i in range(1<<m):
        mask = i^(i>>1)
        if i:
            bit = (mask^previous).bit_length()-1
            current = current+increase[:,bit] if mask&(1<<bit) else current-increase[:,bit]
        previous = mask
        cost = mask.bit_count()
        scores = current.min(axis=2)
        action = scores.argmax(axis=1)
        value = scores[rows,action]
        better = np.ones(n,bool) if cost not in filled else value>profiles[:,cost]
        profiles[better,cost] = value[better]
        best_masks[better,cost] = mask
        best_actions[better,cost] = action[better]
        filled.add(cost)
    return profiles.tolist(),best_masks,best_actions


def check(data,unit,p,epochs,budgets,share):
    q = data[0].shape[1]+data[2].shape[1]
    count = spent = grand = 0
    digest = sha256()
    starts = np.r_[0,np.nonzero(np.diff(epochs))[0]+1,len(epochs)]
    for start,end,budget in zip(starts[:-1],starts[1:],budgets,strict=True):
        values,masks,actions = subset_table([v[start:end] for v in data],p[start:end],share)
        @lru_cache(None)
        def best(i,remaining):
            if i==len(values):
                return 0
            return max(v+best(i+1,remaining-d) for d,v in enumerate(values[i][:remaining+1]))
        grand += best(0,budget)
        remaining = budget
        for i,row in enumerate(values):
            d = next(d for d,v in enumerate(row[:remaining+1]) if best(i,remaining)==v+best(i+1,remaining-d))
            mask,action = int(masks[i,d]),int(actions[i,d])
            assert mask.bit_count()==d
            digest.update(f"{start+i},{mask},{action}\n".encode())
            remaining -= d
            count += 1
        spent += budget-remaining
        best.cache_clear()
    assert count==len(p)
    return Fraction(grand,unit*q*share.denominator),spent,digest.hexdigest()
