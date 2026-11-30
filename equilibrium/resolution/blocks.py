"""Certify finite risk using only source energy sums on a public partition."""
from dataclasses import dataclass

import numpy as np
from qualify import field, risk

LEVELS = ('1', '4', '16', '48', '144', 'full', 'shuffle16')
SHAPES = {'1': (1, 1), '4': (2, 2), '16': (4, 4), '48': (12, 4),
          '144': (12, 12), 'shuffle16': (4, 4)}


@dataclass
class Observation:
    energy: np.ndarray
    work: float
    residual: float
    source: np.ndarray


class Partition:
    def __init__(self, ny, level):
        self.ny, self.nx = ny, 2*ny
        self.direct_pair = level.endswith('_pair')
        level = level.removesuffix('_pair')
        self.level = level
        if level == 'full':
            self.gx,self.gy = self.nx,ny
        elif level == 'half_x':
            self.gx,self.gy = self.nx//2,ny
        elif level == 'half_y':
            self.gx,self.gy = self.nx,ny//2
        else:
            self.gx,self.gy = SHAPES[level]
        assert self.nx % self.gx == ny % self.gy == 0
        self.shuffle = None
        if level == 'shuffle16':
            self.shuffle = np.random.default_rng(7913).permutation(self.nx*ny)

    def tiles(self, values):
        if self.shuffle is not None:
            values = values[..., self.shuffle]
        return values.reshape(*values.shape[:-1], self.gy, self.ny//self.gy,
                              self.gx, self.nx//self.gx)

    def observe(self, cat, source):
        w = field(cat, source)
        energy = w.primal * source
        if self.level != 'full':
            energy = self.tiles(energy).sum(axis=(1, 3)).ravel()
        return Observation(energy, w.work, w.resid, source)

    def bounds(self, obs, young, inv, scale):
        if self.level == 'full':
            denominator = young @ (obs.energy / obs.source)
            dual = inv @ (obs.energy * obs.source)
        elif self.direct_pair:
            ratios = (young / obs.source).reshape(len(young),self.ny,self.nx)
            if self.level == 'half_x':
                first, second = ratios[:,:,::2], ratios[:,:,1::2]
            else:
                first, second = ratios[:,::2,:], ratios[:,1::2,:]
            maxi = np.maximum(first,second).reshape(len(young),-1)
            mini = np.minimum(first,second).reshape(len(young),-1)
            denominator = maxi @ obs.energy
            dual = (1/mini) @ obs.energy
        else:
            ratios = self.tiles(young / obs.source)
            maxi = ratios.max(axis=(2, 4)).reshape(len(young), -1)
            mini = ratios.min(axis=(2, 4)).reshape(len(young), -1)
            denominator = maxi @ obs.energy
            dual = (1/mini) @ obs.energy
        lo = obs.work**2 / denominator * (1-1e-10) - 1e-11
        hi = (np.sqrt(dual)*(1+1e-10) + obs.residual*scale)**2 + 1e-11
        return lo, hi


class BlockJudge:
    def __init__(self, partition):
        self.part = partition
        self.memory = []

    def check(self, cat, rho, k, target, order, nominal=False, fixed=False):
        base = 1e-9+(1-1e-9)*rho**3
        young = cat.maps * base
        inv = 1/young
        scale = np.sqrt(inv.max(axis=1)/cat.lam)
        n = len(young)
        lo, hi = np.zeros(n), np.full(n, np.inf)
        pending = np.ones(n, dtype=bool)
        acquired, ids = [], []

        def add(w):
            l, h = self.part.bounds(w, young, inv, scale)
            np.maximum(l, lo, out=lo)
            np.minimum(h, hi, out=hi)

        def buy(source):
            w = self.part.observe(cat, source)
            add(w)
            acquired.append(w)

        for w in self.memory:
            add(w)
        initial = None
        if nominal:
            buy(base)
            initial = (lo.copy(), hi.copy())
        while risk(lo,k) <= target < risk(hi,k) and pending.any():
            if fixed:
                j = int(order[len(ids)])
            elif not nominal and not ids:
                j = int(order[0])
            else:
                j = int(np.argmax(np.where(pending,hi,-np.inf)))
            buy(young[j])
            pending[j] = False
            ids.append(j)
        self.memory = (self.memory+acquired)[-6:]
        answer = None if risk(lo,k) <= target < risk(hi,k) else risk(hi,k) <= target
        return answer, lo, hi, ids, initial


def pivotal_count(lo, hi, k, target):
    """A lower bound on worst-case point cost for the product box."""
    if risk(lo,k) > target or risk(hi,k) <= target:
        return 0
    eps = 64*np.finfo(float).eps * max(1.,abs(target))
    if risk(lo,k) > target-eps:
        return 0  # No numerically separated accepting witness at this tolerance.
    lower, upper = min(lo), max(hi)
    # The lower endpoint of bisection stays on the accepting side.
    for _ in range(64):
        middle = (lower+upper)/2
        if risk(np.clip(middle,lo,hi),k) <= target-eps:
            lower = middle
        else:
            upper = middle
    scores = np.clip(lower,lo,hi)
    assert risk(scores,k) <= target-eps
    # Demand a strict, numerically resolved flip.
    count = 0
    for j in range(len(lo)):
        v = scores.copy()
        v[j] = hi[j]
        count += risk(v,k) > target+eps
    return int(count)
