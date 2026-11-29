"""Shared paired nonparametric bootstrap of independent environments or episodes."""
import numpy as np
def interval(delta):
    a=np.asarray(delta,float);g=np.random.default_rng(20261129)
    means=a[g.integers(0,len(a),(5000,len(a)))].mean(1)
    return dict(delta=a.mean(),lo=np.percentile(means,2.5),hi=np.percentile(means,97.5),n_pairs=len(a))
