"""Validate the Gaussian sequential bound and its zero-signal marginal counterexample."""

import argparse
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize


OUT = Path("results/icml/native_gaussian.json")
VARIANCE = 1/16
STEP = Fraction(1,256)


def normal_rule(n):
    x, w = hermgauss(n)
    return x*np.sqrt(2), w/np.sqrt(np.pi)


def gaussian_invariant_check():
    """Integrate a genuinely adaptive three-group law with invariant marginals."""
    p = np.array([[.5,.5],[.65,.35],[.6,.4]])
    contrast = np.array([[[1.,-.3],[1.,.3]], [[.15,-.2],[.2,.11]], [[-.18,.1],[.16,.15]]])
    variance = np.array([[[[.08,.018],[.018,.055]],[[.06,-.012],[-.012,.049]]],
                         [[[.07,.009],[.009,.06]],[[.055,-.01],[-.015,.076]]],
                         [[[.09,.03],[.03,.069]],[[.08,.011],[.011,.065]]]])
    # Independent options are discarded until selected; each read block has its
    # own nonsingular and potentially nondiagonal covariance.
    variance = (variance + variance.swapaxes(-1,-2))/2
    first_coefficients = []
    for i in range(2):
        v = -contrast[0].copy()
        v[i] += contrast[0,i]/p[0,i]
        first_coefficients.append(v.ravel())
    errors = np.stack(first_coefficients)
    e, vectors = np.linalg.eigh((errors.T*p[0])@errors)
    extreme = vectors[:,-1]
    covariance_noise = float(np.einsum("gki,gkij,gkj,gk->", contrast, variance, contrast, 1/p))
    points, weights = normal_rule(20)
    grid = np.array(list(product(points, repeat=2)))
    grid_weight = np.outer(weights, weights).ravel()
    evaluations, perturbed, increments = [], [], []
    for r in (np.zeros((3,2,2)), np.array([extreme.reshape(2,2), np.zeros((2,2)),np.zeros((2,2))]),
              np.array([-extreme.reshape(2,2),np.zeros((2,2)),np.zeros((2,2))]),
              np.array([[[.17,.02],[-.23,.13]],[[.2,.16],[.12,.11]],[[-.15,.24],[-.28,.07]]])):
        moment = np.zeros((3,2))
        score_mean_by_choice = np.zeros((3,2,3,2,2))
        score_numerator, sampling_error = 0., 0.
        squared_error, perturbed_error, perturbation_mse, perturbation_mean = 0., 0., 0., 0.
        exact = float(np.sum(contrast*r))
        for first in range(2):
            noise = grid@np.linalg.cholesky(variance[0,first]).T
            noisy_first = noise+r[0,first]
            contribution = noisy_first@contrast[0,first]/p[0,first]
            first_score = np.linalg.solve(variance[0,first], noise.T).T
            for second in range(2):
                probability = p[2,0] + .35*((second==0)-p[1,0])*np.cos(noisy_first[:,0])
                for third in range(2):
                    path = (first,second,third)
                    w = p[0,first]*p[1,second]*grid_weight*(probability if third==0 else 1-probability)
                    assert w.min()>=0
                    for group, option in enumerate(path):
                        moment[group,option] += w.sum()
                        score_mean_by_choice[group,option,0,first] += w@first_score
                    mean = contribution.copy()
                    conditional_noise = 0.
                    for group, option in ((1,second),(2,third)):
                        coefficient = contrast[group,option]/p[group,option]
                        mean += coefficient@r[group,option]
                        conditional_noise += coefficient@variance[group,option]@coefficient
                    score_numerator += w@mean
                    pure = sum(float(contrast[g,k]@r[g,k]/p[g,k]) for g,k in enumerate(path))
                    sampling_error += w.sum()*(pure-exact)**2
                    squared_error += w@((mean-exact)**2+conditional_noise)
                    # The centered second choice is independent of the first measurement,
                    # so multiplying it by a nonlinear first-read function preserves unbiasedness.
                    correction = .4*((second==0)-p[1,0])*np.sin(noisy_first[:,0])
                    perturbation_mean += w@correction
                    perturbation_mse += w@(correction**2)
                    perturbed_error += w@((mean-exact+correction)**2+conditional_noise)
        np.testing.assert_allclose(moment,p,atol=2e-13)
        np.testing.assert_allclose(score_mean_by_choice,0.,atol=2e-13)
        np.testing.assert_allclose(score_numerator, exact, atol=2e-13)
        np.testing.assert_allclose(squared_error,sampling_error+covariance_noise,atol=2e-13)
        np.testing.assert_allclose(perturbation_mean,0.,atol=2e-13)
        evaluations.append(float(squared_error))
        perturbed.append(float(perturbed_error))
        increments.append(float(perturbation_mse))
    bound = float(e[-1])+covariance_noise
    np.testing.assert_allclose(evaluations[1:3],bound,atol=2e-13)
    np.testing.assert_allclose(np.asarray(perturbed[1:3])-np.asarray(evaluations[1:3]),
                               increments[1:3],atol=2e-13)
    assert min(increments[1:3])>.01
    # The other groups' local leading values are strictly smaller.
    for g in (1,2):
        value = sum(float(contrast[g,i]@contrast[g,i])*(1-p[g,i])/p[g,i] for i in range(2))
        assert value < e[-1]
    return {"groups": 3, "coordinates_per_option": 2, "risk_at_zero": evaluations[0],
            "noise_floor": covariance_noise, "first_group_worst_residual_risk": float(e[-1]),
            "exact_minimax_total_risk": bound, "risk_at_worst_signs": evaluations[1:3],
            "risk_at_mixed_signal": evaluations[3], "nonlinear_unbiased_risk_at_worst_signs": perturbed[1:3],
            "risk_increase_at_worst_signs": increments[1:3],
            "marginal_and_score_orthogonality_tolerance": 2e-13}


def certificate():
    """Exact rational certificate for a uniform improvement on the full unit ball."""
    q_min, complement_min = Fraction(15,64), Fraction(23,32)
    worst_b = Fraction(5,6)
    near_slack = Fraction(1,16)
    variance = Fraction(1,16)
    assert Fraction(1,4)-2*STEP >= q_min and 1-(Fraction(1,4)+2*STEP) >= complement_min
    # At a squared first-mode component of at least 15/16, both first
    # coordinates have magnitude at least 1/2, and ||r_B||² <= 1/16.
    mean_h_lower = Fraction(7,8)*Fraction(11,24)
    assert mean_h_lower >= Fraction(3,8)
    derivative_margin = Fraction(1,4)*Fraction(3,8)*(
            16*variance - Fraction(16,9)*(variance+near_slack))
    curvature_bound = 2*(variance+near_slack)*(1/q_min**3+1/complement_min**3)
    assert curvature_bound < 21 and derivative_margin == Fraction(7,96)
    near_gain = STEP*derivative_margin - Fraction(21,2)*STEP**2
    derivative_absolute_bound = Fraction(1,2)*(1+2*variance)/q_min**2
    assert derivative_absolute_bound < 11
    far_gain = (2-worst_b)*near_slack-11*STEP
    certified = Fraction(1,8192)
    assert near_gain > certified and far_gain > certified
    total = Fraction(2)+Fraction(1,4)+Fraction(1,12)
    return {"independent_risk_exact": str(total), "minimum_guaranteed_gain": str(certified),
            "adaptive_risk_upper_exact": str(total-certified), "near_gain_lower": str(near_gain),
            "far_gain_lower": str(far_gain), "change_in_conditional_probability_scale": str(STEP)}


def profile_maximum(profile, preferred_angle):
    """Numerically maximize over the two-dimensional first-group unit disk."""
    candidates = []
    for angle in (preferred_angle, preferred_angle+np.pi, 0., np.pi/2, np.pi):
        solved = minimize(lambda point: -profile(point), [.95, angle],
                          bounds=[(0.,1.),(-2*np.pi,5*np.pi)], method="L-BFGS-B",
                          options={"ftol":1e-14})
        candidates.append(-float(solved.fun))
    return max(candidates)


def worst_counterexample(quadrature):
    # Given the first residual, maximize the second group's quadratic exactly.
    # The remaining disk optimization supplies a diagnostic, not a certificate.
    nodes, weights = normal_rule(quadrature)
    c = np.exp(-2*VARIANCE)
    eps = float(STEP)
    q0 = .25 + eps*(c-np.cos(2*np.sqrt(VARIANCE)*nodes))
    np.testing.assert_allclose(q0@weights,.25,atol=2e-14)

    def profile(z):
        radial, angle = z
        a = radial*np.array([np.cos(angle),np.sin(angle)])
        q = .25+eps*(c-np.cos(2*(a[:,None]+np.sqrt(VARIANCE)*nodes)))
        reciprocal = np.array([(1/q)@weights, (1/(1-q))@weights]).mean(axis=1)
        variance_b = np.linalg.eigvalsh(.25*(np.diag(reciprocal)-np.ones((2,2))))[-1]
        return (a[0]-a[1])**2+(1-radial**2)*variance_b+4*VARIANCE+.25*VARIANCE*reciprocal.sum()

    return profile_maximum(profile,3*np.pi/4)


def check_noise_optima():
    rng = np.random.default_rng(47163)
    nodes, weights = normal_rule(32)
    rows = []
    for case in range(12):
        chosen = rng.dirichlet([5,5])
        a, b = rng.uniform(.7,1.3,2), rng.uniform(.15,.3,2)
        first_variance, second_variance = rng.uniform(.02,.15,(2,2))
        by_noise = b*b*second_variance
        optimum = np.sqrt(by_noise)/np.sqrt(by_noise).sum()
        q0 = optimum.copy() if case%2 else np.array([.23,.77])
        move = np.array([.28,.72])-q0 if case%2 else optimum-q0
        HA = np.diag(a*a/chosen)-np.outer(a,a)
        t, axes = np.linalg.eigh(HA)
        v = axes[:,-1]
        HB = np.diag(b*b/q0)-np.outer(b,b)
        assert t[-1] > np.linalg.eigvalsh(HB)[-1]
        n_a = (a*a*first_variance)@ (1/chosen)
        baseline = t[-1]+n_a+by_noise@(1/q0)
        c = np.exp(-first_variance/2)

        def profile(z, step):
            radial, angle = z
            h = radial*np.array([np.cos(angle),np.sin(angle)])
            signal = h[:,None]+np.sqrt(first_variance[:,None])*nodes
            gate = c[:,None]-np.cos(signal)
            transition = q0+step*gate[:,:,None]*move
            assert transition.min() > 0.
            np.testing.assert_allclose(transition.sum(axis=2),1.,atol=1e-13)
            reciprocals = np.einsum("i,j,ijk->k",chosen,weights,1/transition)
            second = np.diag(b*b*reciprocals)-np.outer(b,b)
            return h@HA@h+n_a+by_noise@reciprocals+(1-radial**2)*np.linalg.eigvalsh(second)[-1]

        angle = np.arctan2(v[1],v[0])
        slope = (chosen@(c*(1-np.cos(v))))*(-by_noise/q0**2)@move
        difference = (profile((1.,angle),1e-5)-profile((1.,angle),-1e-5))/(2e-5)
        np.testing.assert_allclose(difference,slope,atol=2e-9)
        np.testing.assert_allclose(profile((1.,angle),0.),baseline,atol=2e-13)
        estimated = profile_maximum(lambda z: profile(z,1/64),angle)
        improvement = baseline-estimated
        if case%2:
            assert abs(slope)<2e-14 and improvement<0.
        else:
            assert slope<0. and improvement>0.
        rows.append({"case":case,"second_marginals_noise_optimal":bool(case%2),
                     "worst_signal_derivative":float(slope),"numerical_improvement":float(improvement)})
    return rows


def reproduce():
    exhibit = certificate()
    low, high = (worst_counterexample(n) for n in (20,48))
    assert abs(low-high) < 2e-12
    assert high <= float(Fraction(exhibit["adaptive_risk_upper_exact"]))
    exhibit["numerical_worst_risk"] = high
    exhibit["quadrature_risk_difference"] = abs(low-high)
    summary = {"invariant_marginals": gaussian_invariant_check(), "zero_only_counterexample": exhibit,
               "noise_optimality_diagnostics": check_noise_optima()}
    payload = json.dumps(summary, indent=2, allow_nan=False)+"\n"
    OUT.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    reproduce()
