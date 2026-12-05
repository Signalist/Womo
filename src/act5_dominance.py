"""Compare robust decisions using the same possible packet response on both sides."""
import numpy as np

from act5_acquisition import DESIGN, contributions


def dominance_margin(public, bundle, incumbent):
    p, _, hidden, base, floor, _ = public
    fixed = base - floor[bundle].sum(axis=0)
    menu = hidden[bundle].reshape(-1,hidden.shape[-1])
    # At one scalar, the difference of two pairwise surpluses is piecewise affine.
    # Its maximum is attained at an issued value (both exterior tails are constant).
    distances = abs(menu[:,:,None]-menu[:,None,:])
    gain = distances[..., [p]]-distances
    value = contributions(gain,DESIGN)
    bounds = []
    for action in range(menu.shape[-1]):
        if action==incumbent:
            continue
        diff = value[:,:,action,:,None]-value[:,:,incumbent,None,:]
        upper = fixed[action,:,None]-fixed[incumbent,None,:]+diff.max(axis=1).sum(axis=0)
        bounds.append(upper.min(axis=0).max())
    return -int(max(bounds))
