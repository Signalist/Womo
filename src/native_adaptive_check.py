"""Independent finite-transcript checks for sequential native readout."""

import argparse
from fractions import Fraction
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd


OUT = Path("results/icml")


def local_covariance(contrast, probabilities):
    return np.diag(contrast**2/probabilities)-np.outer(contrast, contrast)


def finite_program(signals, contrast, size, mode, marginals=None, average=None):
    """Optimize flows and arbitrary terminal estimators on a finite set of signals."""
    width = len(contrast)
    choices = [tuple(range(size, width)) if i < size else tuple(range(size)) for i in range(width)]
    histories, branches, leaves = {}, {}, {}
    transcripts = []
    for signal in signals:
        rows = []
        for first, later in enumerate(choices):
            history = (first, signal[first])
            histories.setdefault(history, len(histories))
            for second in later:
                branch = (*history, second)
                leaf = (*branch, signal[second])
                branches.setdefault(branch, len(branches))
                leaves.setdefault(leaf, len(leaves))
                rows.append((first, second, branches[branch], leaves[leaf]))
        transcripts.append(np.asarray(rows))

    roots = cp.Variable(width, nonneg=True)
    allocated = cp.Variable(len(branches), nonneg=True)
    estimated = cp.Variable(len(leaves))
    slack = cp.Variable((len(signals), len(transcripts[0])), nonneg=True)
    cap = cp.Variable(nonneg=True)
    constraints = [cp.sum(roots) == 1]
    for first, value in histories:
        ids = [branches[first, value, second] for second in choices[first]]
        constraints.append(cp.sum(allocated[ids]) == roots[first])
        if mode == "static" and value != 0:
            default = [branches[first, 0., second] for second in choices[first]]
            constraints.append(allocated[ids] == allocated[default])
    if marginals is not None:
        zero = transcripts[0]
        assert np.all(signals[0] == 0)
        for k in range(width):
            ids = zero[(zero[:, 0] == k) | (zero[:, 1] == k), 2]
            constraints.append(cp.sum(allocated[ids]) == marginals[k])

    for i, (r, paths) in enumerate(zip(signals, transcripts)):
        target = float(r@contrast)
        mass, scores = allocated[paths[:, 2]], estimated[paths[:, 3]]
        excess = scores-target*mass
        constraints += [cp.sum(scores) == target,
                        cp.SOC(mass+slack[i], cp.vstack([2.*excess, mass-slack[i]]), axis=0)]
    expected_risks = cp.sum(slack, axis=1)
    if average is None:
        constraints.append(expected_risks <= cap)
        objective = cap
    else:
        weight, bound = average
        constraints.append(expected_risks <= bound)
        objective = weight@expected_risks
    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-8, tol_gap_rel=1e-8, tol_feas=1e-8)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise ValueError(problem.status)
    feasibility = max(float(np.max(c.violation())) for c in constraints)
    if feasibility > 2e-7:
        raise ValueError(f"{problem.status} with excessive primal residual: {feasibility}")
    return float(problem.value), problem.status, feasibility


def check_minimax():
    random = np.random.default_rng(94521)
    rows = []
    for case in range(12):
        size, right_width = 2+case%2, 2+(case//2)%3
        probabilities = [random.dirichlet(np.ones(k)*2) for k in (size, right_width)]
        contrast = random.uniform(.35, 1., size+right_width)
        l, r = [local_covariance(d, p) for d, p in
                zip((contrast[:size], contrast[size:]), probabilities)]
        values_left, axes_left = np.linalg.eigh(l)
        values_right, axes_right = np.linalg.eigh(r)
        t = max(values_left[-1], values_right[-1])
        vectors = [np.r_[axes_left[:, -1], np.zeros(right_width)],
                   np.r_[np.zeros(size), axes_right[:, -1]]]
        # The finite domain must also include the local observations at both
        # extremal signals. Single-coordinate probes at arbitrary levels do
        # not identify a nonlinear decoder's values at the extremal levels.
        vectors.extend(np.diag(vectors[0]+vectors[1]))
        vectors.extend([z/np.linalg.norm(z) for z in random.normal(size=(3, len(contrast)))])
        signals = np.row_stack([np.zeros(len(contrast)), *vectors, *[-v for v in vectors]])
        observed, status, feasible = finite_program(
            signals, contrast, size, mode="adaptive", marginals=np.concatenate(probabilities))
        rows.append({"case": case, "left_choices": size, "right_choices": right_width,
                     "finite_signals": len(signals), "independent_formula": t, "adaptive_optimum": observed,
                     "absolute_error": abs(observed-t), "relative_error": abs(observed-t)/t,
                     "status": status, "primal_violation": feasible})
    result = pd.DataFrame(rows)
    assert result.relative_error.max() < 5e-7, result.to_string(index=False)
    result.to_csv(OUT/"native_adaptive_minimax.csv", index=False)
    print(len(result), "minimax optimizations, maximum relative gap", result.relative_error.max())


def fractions_example(m):
    # Every active coordinate is equally likely. For fixed q, Jensen makes uniform q optimal.
    baseline = sum(Fraction(1,m)*(1/Fraction(1,m)-1) for _ in range(m))/(8*(m-1))
    # A single adaptive read routes 3/4 of the mass to the coordinate indicated by the first group.
    active = Fraction(3,4)
    adaptive = sum(prob*(factor-1)**2 for prob, factor in
                   ((active, 1/active), (1-active, Fraction(0))))/(8*(m-1))
    assert baseline == Fraction(1,8) and adaptive == Fraction(1,24*(m-1))
    hints = [Fraction(1+i,4*m) for i in range(m)]
    assert max(2*h*h+Fraction(1,4) for h in hints) < 1
    return baseline, adaptive


def check_separation():
    rows = []
    for m in (2,3,4,8,16,32,64):
        exact_static, example_adaptive = fractions_example(m)
        statement = {"second_group_choices": m, "static_formula": str(exact_static),
                     "adaptive_example": str(example_adaptive),
                     "static_to_example_mse": str(exact_static/example_adaptive)}
        if m <= 4:
            # Include counterfactual zero and signed coordinate impulses under each fixed hint.
            # This enforces unbiasedness even where a prior realization has zero mass.
            contrast = np.r_[1., 1., np.full(m, np.sqrt(.5/(m-1)))]
            signals = [np.zeros(m+2)]
            weights = [0.]
            for h in range(m):
                hint = (1+h)/(4*m)
                x = np.r_[hint, hint, np.zeros(m)]
                signals.append(x)
                weights.append(0.)
                for i in range(m):
                    for sign in (-1,1):
                        y = x.copy()
                        y[2+i] = sign*.5
                        signals.append(y)
                        weights.append(1/(2*m) if i == h else 0.)
            unit = np.r_[np.sqrt(.5), -np.sqrt(.5), np.zeros(m)]
            signals.extend([unit, -unit])
            weights.extend([0.,0.])
            X, w = np.asarray(signals), np.asarray(weights)
            static, static_status, fs = finite_program(X, contrast, 2, mode="static", average=(w, 2.))
            adaptive, adaptive_status, fa = finite_program(X, contrast, 2, mode="adaptive", average=(w, 2.))
            assert abs(static-float(exact_static)) < 2e-7 and adaptive <= float(example_adaptive)+2e-7
            statement.update({"static_finite_optimum": static, "adaptive_finite_optimum": adaptive,
                              "static_status": static_status, "adaptive_status": adaptive_status,
                              "max_primal_violation": max(fs, fa)})
        rows.append(statement)
    pd.DataFrame(rows).to_csv(OUT/"native_adaptive_separation.csv", index=False)
    print("Separation validated on the constructed prior.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("minimax", "separation", "both"), default="both", nargs="?")
    mode = parser.parse_args().mode
    if mode in ("minimax", "both"):
        check_minimax()
    if mode in ("separation", "both"):
        check_separation()
