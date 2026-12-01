"""Compare the rank-two biased minimax solution against unrestricted moment optimization."""
from itertools import product

import numpy as np
import pandas as pd

from channel_spectrum import finite_atoms, rank_two_biased
from spectrum_audit import OUT


def unrestricted(s):
    import cvxpy as cp
    # In each orthant, moments of (1, |diag A|) are completely positive of order three.
    mass, mean, signed, absolute = 0, 0, 0, 0
    constraints = []
    rank = len(s)
    for sign in product((-1.,1.),repeat=rank):
        transform = np.diag(sign)
        h = cp.Variable((rank+1,rank+1), symmetric=True)
        constraints.extend([h >> 0, h >= 0])
        mass += h[0,0]
        mean += transform @ h[1:,0]
        signed += transform @ h[1:,1:] @ transform
        absolute += h[1:,1:]
    t = cp.Variable()
    shifted = signed - cp.outer(mean,s) - cp.outer(s,mean) + np.outer(s,s)
    constraints.extend([mass == 1, t*np.eye(rank)-shifted >> 0])
    for i in range(rank):
        for j in range(i+1,rank):
            constraints.extend([absolute[i,j]+signed[i,j] <= t, absolute[i,j]-signed[i,j] <= t])
    problem = cp.Problem(cp.Minimize(t), constraints)
    problem.solve(solver="CLARABEL", tol_gap_rel=1e-10, tol_gap_abs=1e-10, tol_feas=1e-10)
    if problem.status not in ("optimal","optimal_inaccurate"):
        raise ValueError(problem.status)
    return float(t.value), problem.status


def actual(s, masses):
    prob, atoms = finite_atoms(*masses)
    e = (atoms - np.diag(s)).reshape(len(prob), -1)
    return e.T @ (prob[:,None]*e)


def main():
    rows = []
    symmetric = np.eye(4)
    symmetric[1:3,1:3] = .5
    for q in [*np.linspace(.05,1,20), .001, .005, .01, .025, .999999]:
        s = np.array([1.,q])
        t,law = rank_two_biased(s)
        opt,status = unrestricted(s)
        op_difference = np.linalg.norm(actual(s,law)-t*symmetric,ord=2)
        np.testing.assert_allclose(op_difference,0,atol=2e-14)
        np.testing.assert_allclose(t,opt,rtol=0,atol=3e-7)
        rows.append(dict(s2=q,exact=t,unrestricted=opt,status=status,atom_error=op_difference))
    rng = np.random.default_rng(72390)
    worst = 0.
    for i in range(100):
        s = np.array([1., rng.uniform(.01,1.)])
        t,(p,x) = rank_two_biased(s)
        tail = np.sort(rng.uniform(0,min(s[1],t/(2*(p@x)[0])),size=1+i%5))[::-1]
        full = np.r_[s,tail]
        masses = np.column_stack([x,np.broadcast_to(tail,(len(x),len(tail)))])
        value = np.linalg.eigvalsh(actual(full,(p,masses)))[-1]
        worst = max(worst,abs(value-t))
    np.testing.assert_allclose(worst,0.,atol=2e-14)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"bias_rank_two_validation.csv",index=False)
    print("Unrestricted conic maximum discrepancy",np.max(abs(df.exact-df.unrestricted)),
          "projector discrepancy",df.atom_error.max(),"100 lifted spectra",worst)


if __name__ == "__main__":
    main()
