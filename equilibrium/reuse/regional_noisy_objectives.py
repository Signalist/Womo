"""Verify noisy certificate and acceptance rankings on the original masks."""
import csv
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from regional_feed_resistance import FOOTPRINTS, Q, R
from regional_read_objectives import sharp_range


P, H = F(1,3), F(2,3)
Z, W = Q-P, R-P
D_MAX = F(1,100)
LOCAL_LOWER = F(7,1000)
RADII = (F(0), F(1,400), F(1,200), D_MAX)


def pressure(hit):
    return 1/(1-hit/2)


def hit_ceiling(benchmark, excess):
    return 2*(1-1/(pressure(benchmark)+excess))


def affine_witnesses(d):
    flat_cap = hit_ceiling(P, LOCAL_LOWER)
    high_cap = hit_ceiling(R, LOCAL_LOWER)
    delta = flat_cap-P
    slope = (Q-P)/(Q-Z)
    weight = W/Q
    margins = (slope*(W-d-2*delta)-(delta+d),
               Z-delta-((1-weight)*(Z+2*delta)+weight*d),
               (Q-R)/(Q-Z)*(R-flat_cap)-(high_cap-R+d))
    assert min(margins) > 0
    return ((Z,P), (F(0),W), (Z,R)), (flat_cap,flat_cap,high_cap), margins


def conditional_bounds(index, report, d):
    physical_max = Q if index < 3 else R
    left, right = max(0, report-d), min(physical_max, report+d)
    knots = ((Z,P), (W,), (Z,R), (W,), (R-W,))[index]
    states = {left, right} | {k for k in knots if left <= k <= right}
    bounds = [sharp_range(Q, index, t) for t in states]
    return min(pair[0] for pair in bounds), max(pair[1] for pair in bounds)


def original_matrices():
    shares = np.array([[1,0,0], [-1,-1,0], [0,1,0], [0,0,1], [0,0,-1]], dtype=float)
    offset = np.array([0,Q,0,0,R], dtype=float)
    masks = np.array(FOOTPRINTS, dtype=float)
    return shares, offset, masks@shares, masks@offset


def compatible_inputs(index, report, d, shares, offset):
    coefficients = np.vstack(([1,1,0], shares[index], -shares[index]))
    reference = float(report)-offset[index]
    limits = [float(Q), reference+float(d), -reference+float(d)]
    return coefficients, limits


def original_interval(index, report, d, matrices):
    shares, offset, hits, cover = matrices
    geometry, rhs = compatible_inputs(index, report, d, shares, offset)
    bounds = [(0,float(Q)), (0,float(Q)), (0,float(R))]
    minimum = linprog([0,0,0,1], A_ub=np.vstack((np.column_stack((geometry,np.zeros(3))),
                                                np.column_stack((hits,-np.ones(len(hits)))))),
                      b_ub=np.r_[rhs,-cover], bounds=[*bounds,(0,1)])
    assert minimum.success, minimum.message
    maxima = []
    for pos, hit in enumerate(hits):
        result = linprog(-hit, A_ub=geometry, b_ub=rhs, bounds=bounds)
        assert result.success, result.message
        maxima.append(cover[pos]-result.fun)
    return minimum.fun, max(maxima)


def witness_lp(read, replies, caps, d, matrices):
    shares, offset, hits, cover = matrices
    constraints, limits = [], []
    for t in (F(0), Q):
        geometry, rhs = compatible_inputs(read, t, d, shares, offset)
        zeros = np.zeros_like(geometry)
        constraints.extend(np.column_stack((zeros,geometry) if t else (geometry,zeros)))
        limits.extend(rhs)
    for t, cap in zip(replies, caps, strict=True):
        position = float(t/Q)
        constraints.extend(np.column_stack(((1-position)*hits, position*hits)))
        limits.extend(float(cap)-cover)
    bounds = [(0,float(Q)), (0,float(Q)), (0,float(R))]*2
    return linprog(np.zeros(6), A_ub=constraints, b_ub=limits, bounds=bounds).status


def exact_remote_upper(d):
    derivative_down = F(25,32)
    derivative_crossing = F(18,25)
    # The second factor below bounds the increasing term on its active set.
    assert (R/2) < 1-(Q+R+d)/4
    bound = max(derivative_down*d/3, derivative_crossing*(1-(W-d)/R)*d)
    assert bound <= 5*d/8
    return 5*d/8


def rates(d):
    z = (1-H+2*d)/Q
    assert 0 < z < 1 and 0 < (1-H+2*d)/R < 1
    ordinary = 2*z-z*z
    direct = z*z
    remote = (1-H+2*d)/R
    assert direct < min(ordinary,remote)
    return ordinary, ordinary, direct, remote, remote


def main():
    matrices = original_matrices()
    comparisons = 0
    rows = []
    for d in RADII:
        replies, caps, _ = affine_witnesses(d)
        for index, pair in enumerate(replies):
            assert witness_lp(index, pair, (caps[0],caps[index]), d, matrices) == 2
        for i in range(5):
            length = Q if i < 3 else R
            for report in {length*j/16 for j in range(17)}:
                for radius in {d,2*d}:
                    bounds = conditional_bounds(i, report, radius)
                    actual = original_interval(i, report, radius, matrices)
                    assert all(abs(float(f)-a)<1e-8 for f,a in zip(bounds,actual,strict=True))
                    comparisons += 1
                if i >= 3:
                    read_x = report if i==3 else R-report
                    x = d + (1-2*d/R)*read_x
                    c = (Q-x)/2
                    assert abs(x-read_x) <= d
                    mass = (Q-c,0,c,x,R-x)
                    hits = [sum(value for value,take in zip(mass,mask,strict=True) if take)
                            for mask in FOOTPRINTS]
                    minimum,_ = conditional_bounds(i, report, d)
                    assert pressure(max(hits))-pressure(minimum) <= exact_remote_upper(d)
        a, b, c, x, y = rates(d)
        rows.append([d, LOCAL_LOWER, exact_remote_upper(d), a, b, c, x, y, x-c])
    with Path(__file__).with_name('regional-noisy-objectives.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('noise_radius','strict_local_regret_lower','remote_regret_upper',
                         'fallback_a','fallback_b','fallback_c','fallback_x','fallback_y','gap'))
        writer.writerows(rows)
    print('Original masks checked at', comparisons, 'noisy intervals and 12 affine exclusions.')
    print('One percent noise gives acceptance-optimal fallback', rows[-1][5],
          'and certificate-optimal fallback', rows[-1][6], 'with gap', rows[-1][-1])


if __name__=='__main__':
    main()
