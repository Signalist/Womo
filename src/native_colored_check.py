"""Verify the sharp cross-moment radius by constructing feasible robust rank-one moves."""

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path("results/icml/native_colored_check.json")


def sectors(d,p):
    weight = np.diag(d/p)
    error = weight-d[:,None]
    return weight,np.linalg.svd(error*np.sqrt(p),full_matrices=False)


def check():
    rng = np.random.default_rng(527932)
    tests = []
    for trial in range(40):
        m,n = rng.integers(3,8,size=2)
        d,e = rng.uniform(.4,1.1,m),rng.uniform(.4,1.1,n)
        p,q = rng.dirichlet(np.full(m,3.)),rng.dirichlet(np.full(n,3.))
        baseline = p[:,None]*q
        A,(U,a,S) = sectors(d,p)
        B,(V,b,T) = sectors(e,q)
        worst = max(a[0],b[0])**2
        admitted_a = (a**2 < worst*(1-1e-10))&(a>1e-10)
        admitted_b = (b**2 < worst*(1-1e-10))&(b>1e-10)
        x,y = U[:,admitted_a],V[:,admitted_b]
        nominal = rng.normal(size=(m,n))
        j,val,l = np.linalg.svd(x.T@nominal@y,full_matrices=False)
        left,right = x@j[:,0],y@l[0]
        move = -np.outer(left,right)
        L = np.sqrt(p)[:,None]*S[admitted_a].T/a[admitted_a]
        R = np.sqrt(q)[:,None]*T[admitted_b].T/b[admitted_b]
        delta = -np.outer(L@j[:,0],R@l[0])
        negative = delta < 0
        probability_limit = (baseline[negative]/-delta[negative]).min()
        slack_a = (worst-a[admitted_a]**2)**.5
        slack_b = (worst-b[admitted_b]**2)**.5
        variance_limit = 1/(np.linalg.norm(j[:,0]/slack_a)*np.linalg.norm(l[0]/slack_b))
        size = .5*min(probability_limit,variance_limit)
        pi = baseline+size*delta
        np.testing.assert_allclose(pi.sum(axis=1),p,atol=1e-13,rtol=1e-12)
        np.testing.assert_allclose(pi.sum(axis=0),q,atol=1e-13,rtol=1e-12)
        assert pi.min()>=0
        actual = A@(pi-baseline)@B.T
        np.testing.assert_allclose(actual,size*move,atol=1e-13,rtol=1e-11)
        h = np.block([[np.diag(d*d/p)-np.outer(d,d),actual],
                      [actual.T,np.diag(e*e/q)-np.outer(e,e)]])
        worst_ratio = float(np.linalg.eigvalsh(h)[-1]/worst)
        assert abs(worst_ratio-1)<1e-12
        lead = val[0]
        guarantees = []
        for scale in (.9,1.1):
            radius = scale*lead
            adversary = radius*move
            np.testing.assert_allclose(np.linalg.norm(adversary,2),radius,atol=1e-13)
            # Fixed sufficiently large diagonals make the entire uncertainty ball PSD.
            diagonal = np.linalg.norm(nominal,2)+radius+1
            M = np.block([[diagonal*np.eye(m),nominal+adversary],
                          [nominal.T+adversary.T,diagonal*np.eye(n)]])
            noisy = np.array([np.r_[A[:,i],B[:,j]] for i in range(m) for j in range(n)])
            exact = ((pi-baseline).ravel()*np.einsum("ni,ij,nj->n",noisy,M,noisy)).sum()
            formula = 2*size*(radius-lead)
            np.testing.assert_allclose(exact,formula,rtol=1e-11,atol=1e-12)
            guarantees.append(float(exact))
        tests.append({"case":trial,"left_options":int(m),"right_options":int(n),
                      "threshold":float(lead),"variance_ratio":worst_ratio,
                      "change_below_threshold":guarantees[0],"change_above_threshold":guarantees[1]})
    output = {"cases":tests,"strict_improvement_below_radius":all(row["change_below_threshold"]<0 for row in tests),
              "rank_one_move_can_lose_above_radius":all(row["change_above_threshold"]>0 for row in tests)}
    OUT.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(len(tests),"robust rank-one checks, all exact covariance and extremal-noise checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    check()
