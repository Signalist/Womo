"""Correct and certify a proposed set using only the labels actually requested."""
from fractions import Fraction
from functools import lru_cache
from math import ceil, log

import numpy as np

from finite_counts import upper_total

ALPHA = Fraction(1,60)


def sparse_size(budget, pilot_hits, alpha=ALPHA):
    return min(budget//4, ceil(budget*(log(1/alpha)/(1+pilot_hits))**(1/3)))


@lru_cache(maxsize=16384)
def endpoint(tail_size, reserve, hits, alpha=ALPHA):
    return upper_total(tail_size, reserve, hits, tail=alpha)


def allocation_orders(proposal, n, rng):
    half = len(proposal)//2
    return np.r_[proposal[:half],rng.permutation(proposal[half:])],rng.permutation(n)


def audit_ranking(proposal, n, read_labels, rng, alpha=ALPHA):
    """Return the purchased indices and paid report for a fixed ranked proposal.

    Each call to read_labels receives fresh window indices and returns one
    binary label per index in order. The caller supplies independent randomness.
    """
    proposal = np.asarray(proposal)
    b = len(proposal)
    if not 4 <= b < n or not 0 < alpha < 1:
        raise ValueError("Require 4 <= budget < archive size and 0 < alpha < 1")
    if (proposal.ndim != 1 or not np.issubdtype(proposal.dtype,np.integer)
            or len(np.unique(proposal)) != b or proposal.min()<0 or proposal.max()>=n):
        raise ValueError("Proposal must contain distinct valid integer window indices")

    def hits(indices):
        if not len(indices):
            return 0
        labels = np.asarray(read_labels(indices))
        if labels.shape!=indices.shape or not np.isin(labels,[0,1]).all():
            raise ValueError("A purchase requires one binary label per window")
        return int(labels.sum())

    order,lottery = allocation_orders(proposal,n,rng)
    start = b-b//4
    pilot = hits(order[:start])
    s = sparse_size(b,pilot,alpha)
    core = order[:b-s]
    h = pilot+hits(core[start:])
    unread = np.ones(n,bool)
    unread[core] = False
    sample = lottery[unread[lottery]][:s]
    x = hits(sample)
    denom = min(b,h+endpoint(n-len(core),s,x,alpha))
    return np.r_[core,sample],dict(pilot_hits=pilot,reserve=s,core_hits=h,tail_hits=x,
                                  denominator_upper=denom,corrected=h+x,
                                  certificate=(h+x)/denom if denom else 1.)
