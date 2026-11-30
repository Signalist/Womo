"""Fixed total flow between equipotential plenums on a square Q1 mesh."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solveh_banded
from scipy.sparse.linalg import spsolve
from skfem import Basis, ElementQuad1, MeshQuad, asm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'margins'))
from strip_model import MAPS, N, WEAK, darcy


class Plenum:
    def __init__(self, n=N):
        # Number by column and collapse all inlet nodes to a common potential.
        self.size = 1 + (n - 1) * (n + 1)
        nodes = np.zeros((n + 1, n + 1), dtype=int)
        nodes[:, 1:-1] = 1 + np.arange(self.size - 1).reshape(n - 1, n + 1).T
        nodes[:, -1] = self.size
        self.nodes = nodes
        self.dofs = np.stack([nodes[:-1, :-1], nodes[:-1, 1:],
                              nodes[1:, 1:], nodes[1:, :-1]], axis=-1).reshape(-1, 4)
        rows, cols = np.broadcast_arrays(self.dofs[:, :, None], self.dofs[:, None, :])
        use = (rows < self.size) & (rows >= cols)
        self.element, i, j = np.where(use)
        self.local = darcy.LOCAL[i, j]
        offsets = (rows - cols)[use]
        self.index = offsets * self.size + cols[use]
        self.shape = (offsets.max() + 1, self.size)
        self.flow = np.zeros(self.size)
        self.flow[0] = 1.

    def potential(self, material):
        data = np.bincount(self.index, weights=self.local * material.ravel()[self.element],
                           minlength=np.prod(self.shape)).reshape(self.shape)
        return solveh_banded(data, self.flow, lower=True, check_finite=False)

    def pressure(self, material):
        return float(self.potential(material)[0])

    def solve(self, material):
        p = np.append(self.potential(material), 0.)
        v = p[self.dofs]
        energy = material.ravel() * np.einsum('ei,ij,ej->e', v, darcy.LOCAL, v)
        assert abs(energy.sum() - p[0]) < 1e-11
        return float(p[0]), energy


class Independent:
    """Impose unit head on distinct inlet nodes and recover flow from reactions."""
    def __init__(self, n):
        grid = np.linspace(0., 1., n + 1)
        mesh = MeshQuad.init_tensor(grid, grid)
        self.basis = Basis(mesh, ElementQuad1(), intorder=4)
        xy = np.floor(n * mesh.p[:, mesh.t].mean(axis=1)).astype(int)
        self.cell = xy[1] * n + xy[0]
        self.left = mesh.p[0] == 0.
        self.right = mesh.p[0] == 1.
        self.free = ~(self.left | self.right)

    def pressure(self, material):
        k = asm(darcy.diffusion, self.basis, k=material.ravel()[self.cell, None])
        p = self.left.astype(float)
        p[self.free] = spsolve(k[self.free][:, self.free], -(k @ p)[self.free])
        reactions = k @ p
        q = reactions[self.left].sum()
        assert q > 0 and abs(q + reactions[self.right].sum()) < 1e-10
        assert abs(q - p @ reactions) < 1e-10 and np.max(abs(reactions[self.free])) < 1e-10
        return float(1. / q)


def trial_bounds(material):
    # For strip j the whole column has permeability multiplied by WEAK.
    delta = 1 / WEAK - 1
    column = 1 / material.mean(axis=0)
    lower = column.mean() + delta * column / N
    inv = 1 / material
    row_resistance = inv.mean(axis=1, keepdims=True) + (delta / N) * inv
    upper = 1 / (1 / row_resistance).mean(axis=0)
    return lower, upper


def smoke():
    fast, reference = Plenum(), Independent(N)
    bands = np.linspace(.7, 2.5, N)
    constant = np.ones((N, N))
    for a, truth in [(1.7 * constant, 1 / 1.7),
                     (bands[None, :] * constant, (1 / bands).mean()),
                     (bands[:, None] * constant, 1 / bands.mean()),
                     (MAPS[12], 1 + (1 / WEAK - 1) / N)]:
        np.testing.assert_allclose([fast.pressure(a), fast.solve(a)[0], reference.pressure(a)],
                                   truth, rtol=0, atol=1e-11)
    a = .7 + np.random.default_rng(81072).uniform(0., 1.8, size=(N, N))
    lo, hi = trial_bounds(a)
    for j, m in enumerate(MAPS):
        p = reference.pressure(a * m)
        np.testing.assert_allclose(p, fast.pressure(a * m), atol=1e-11, rtol=0)
        assert lo[j] - 1e-12 <= p <= hi[j] + 1e-12
    print('Passed uniform, series, parallel, obstructed slab and 32 heterogeneous flows.')


if __name__ == '__main__':
    smoke()
