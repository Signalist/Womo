"""Spectrum-dependent bounds and physical rank-one readout designs for vector score differences."""
from itertools import combinations, product

import numpy as np
from scipy.optimize import brentq


def spectrum_bounds(s):
    """Return a lower bound for every unbiased design and the risk of the lifted design."""
    s = np.asarray(s, dtype=float)
    if s.ndim != 1 or not len(s) or np.any(s<0) or np.any(np.diff(s)>0):
        raise ValueError("Expected singular values in descending order")
    if len(s)<2 or s[1]==0:
        return 0.,0.
    t0 = s[0]*s[1]
    third = s[2] if len(s)>2 else 0.
    upper = max(t0,2*s[0]*third)
    if third<=s[1]/2:
        return t0,upper
    # Divide through by t0 to keep the root tolerance relative to the problem scale.
    def residual(x):
        return np.linalg.norm(np.maximum(2*s[1:]/s[1]-x,0.))-x
    root = brentq(residual,1.,2*np.sqrt(len(s)-1),xtol=1e-14)
    return t0*root,upper


def lifted(s):
    """Diagonal masses for a signed-square-root atom in any rank, before the sign draw."""
    s = np.asarray(s,dtype=float)
    if len(s)==1 or s[1]==0:
        return np.ones(1),s[None].copy()
    major,minor = s[:2]
    masses = np.tile(s,(2,1))
    masses[0,:2] = [major+minor,0.]
    masses[1,:2] = [.5*major,.5*major+minor]
    probabilities = np.array([major,2*minor])/(major+2*minor)
    return probabilities,masses


def line_masses(s,loading):
    """A two-point law on s+z*loading with mean s, Var(z)=1 and nonnegative masses."""
    s = np.asarray(s,dtype=float)
    positive = loading>0
    negative = loading<0
    left = np.min(s[positive]/loading[positive])
    right = np.min(s[negative]/(-loading[negative]))
    if left*right<1.-1e-12:
        raise ValueError("No nonnegative two-point realization on this line")
    # Use both endpoints proportionately; this keeps probabilities away from machine zero.
    left = np.sqrt(left/right)
    right = 1/left
    x = np.array([s-left*loading,s+right*loading])
    if x.min() < -1e-12*max(s):
        raise ValueError("Infeasible diagonal atom")
    return np.array([right,left])/(left+right),np.maximum(0.,x)


def spiked(s,theta):
    """Residual/noise frontier for (a,b,...,b), a>=4b and at least two tails."""
    s = np.asarray(s,dtype=float)
    m = len(s)-1
    if m<2 or s[1]<=0 or s[0]<4*s[1] or not np.allclose(s[1:],s[1],rtol=1.e-14,atol=0):
        raise ValueError("Expected a positive spike of at least four times its repeated tail")
    if not np.arctan(1/np.sqrt(m))-1e-14<=theta<=np.pi/4+1e-14:
        raise ValueError("Angle lies outside the efficient interval")
    risk = 2*s[0]*s[1]/(1+np.sin(2*theta)/np.sqrt(m))
    h = np.r_[np.cos(theta),np.full(m,-np.sin(theta)/np.sqrt(m))]
    return line_masses(s,np.sqrt(risk)*h)


def lower_attaining(s):
    """Additional sufficient condition to attain the all-rank lower bound at zero readout noise."""
    t,upper = spectrum_bounds(s)
    if t==upper:
        return lifted(s)
    s = np.asarray(s,dtype=float)
    w = np.maximum(2*s[0]*s[1:]/t-1,0.)
    if 2*s[1]*s[2]+t*w[0]*w[1] > t*(1+1.e-13):
        return None
    return line_masses(s,np.sqrt(t/2)*np.r_[1.,-w])


def sample_channel(u,vh,prob,masses,rng):
    """Draw one physical axis and its time decoder before accessing the future record."""
    x = masses[rng.choice(len(prob),p=prob)]
    b = np.sqrt(x)*rng.choice([-1.,1.],size=len(x))
    norm = np.linalg.norm(b)
    if norm==0:
        return vh[0].copy(), np.zeros(len(u))
    return (b@vh)/norm, (u@b)*norm


def finite_atoms(prob,masses):
    """Enumerate the signed rank-one matrices in the singular frame for small-rank checks."""
    r = masses.shape[1]
    signs = np.array([(1.,*tail) for tail in product((-1.,1.),repeat=r-1)])
    atoms = []
    probabilities = []
    for p,x in zip(prob,masses):
        v = np.sqrt(x)*signs
        atoms.extend(v[:,:,None]*v[:,None,:])
        probabilities.extend(np.full(len(signs),p/len(signs)))
    return np.array(probabilities),np.array(atoms)


def exact_moments(prob,masses):
    mean = prob@masses
    second = masses.T@(prob[:,None]*masses)
    largest = np.linalg.eigvalsh(second-np.outer(mean,mean))[-1]
    cross = second[np.triu_indices(len(mean),1)]
    if cross.size:
        largest = max(largest,2*max(cross))
    return float(largest),float(second.sum())


def rank_three_radius(edges):
    """Least spectral radius of a symmetric completion for sorted nonnegative edges."""
    a, b, c = edges
    h = np.hypot(a, b)
    if c == 0 or c * h <= a * b:
        return h
    return (a * (b / c) + a * (c / b) + b * (c / a)) / 2


def rank_three_exact(s):
    """Exact worst-residual coefficient for one fixed channel and three singular values."""
    s = np.asarray(s, dtype=float)
    if s.shape != (3,) or np.any(~np.isfinite(s)) or np.any(s < 0) or np.any(np.diff(s) > 0):
        raise ValueError("Expected three finite, nonnegative, descending singular values")
    if s[2] <= s[1] / 2:
        return float(s[0] * s[1])
    ratios = np.array([1., s[2] / s[1], s[2] / s[0]])
    def residual(x):
        return rank_three_radius(np.maximum(2 * ratios / x - 1, 0)) - 1
    return s[0] * s[1] * brentq(residual, 1., 2., xtol=1e-14)


def rank_three_masses(s):
    """Construct at most three nonnegative mass vectors attaining the residual optimum."""
    s = np.asarray(s, dtype=float)
    t = rank_three_exact(s)
    if s[2] <= s[1] / 2:
        return lifted(s)
    a, b, c = np.maximum(2 * np.array([s[0]*s[1], s[0]*s[2], s[1]*s[2]]) / t - 1, 0.)
    h = np.hypot(a, b)
    if c * h <= a * b:
        completion = np.array([[0., a, b], [a, -c*b/a, c], [b, c, -c*a/b if b else 0.]])
        normal = np.array([1., a/h, b/h])
    else:
        normal = np.sqrt([a*b/c, a*c/b, b*c/a])
        completion = np.outer(normal, normal) - np.eye(3)
    moment = np.outer(s, s) + (t/2) * (np.eye(3) - completion)
    return _nonnegative_three_masses(moment, normal, s)


def _nonnegative_three_masses(moment, normal, mean):
    """Realize a three-coordinate second moment with a constant normal component."""
    scale = np.sqrt(np.diag(moment))
    pairs = ((0, 1), (0, 2), (1, 2))
    j, k = max(pairs, key=lambda pair: moment[pair] / (scale[pair[0]] * scale[pair[1]]))
    order = [3-j-k, j, k]
    # The largest correlation stays positive after the first elimination.
    permuted = moment[np.ix_(order, order)]
    first = permuted[:, 0] / np.sqrt(permuted[0, 0])
    tail = permuted[1:, 1:] - np.outer(first[1:], first[1:])
    second = tail[:, 0] / np.sqrt(tail[0, 0])
    third = np.sqrt(max(0., tail[1, 1] - second[1]**2))
    factor = np.column_stack((first, np.r_[0., second], [0., 0., third]))[np.argsort(order)]
    roots = normal @ factor / (normal @ mean)
    keep = roots > 0
    return roots[keep]**2, (factor[:, keep] / roots[keep]).T


def rank_two_biased(s):
    """Optimal noiseless squared-error coefficient and nonnegative signed-atom law."""
    s = np.asarray(s, dtype=float)
    if s.shape != (2,) or np.any(~np.isfinite(s)) or not 0 <= s[1] <= s[0]:
        raise ValueError("Expected two descending nonnegative singular values")
    p, q = s
    if q == 0:
        return 0., (np.ones(1), s[None].copy())
    # Work in units of p to avoid cancellation in the smaller mean.
    ratio = q / p
    norm = np.hypot(1., ratio)
    den = 1 + ratio + norm
    rate = 2 / den
    first = 1 - rate * ratio**2 / norm
    # The smaller mean divided by p is ratio**2 * small. Cancel the common
    # powers analytically when forming the second atom and its probability.
    small = (1 + ratio * (norm + 2) / ((norm + 1) * norm)) / den
    active = 1 / (1 + (rate / (norm * small))**2)
    masses = np.array([[p * (first + ratio * small), 0.],
                       [p * rate**2 / (2*small), q * (ratio * small / active)]])
    return (q*rate)**2, (np.array([1-active, active]), masses)


def rank_three_biased(s):
    """Noiseless biased optimum, attainable mass law, and active-edge diagnostics."""
    s = np.asarray(s, dtype=float)
    if s.shape != (3,) or np.any(~np.isfinite(s)) or np.any(s < 0) or np.any(np.diff(s) > 0):
        raise ValueError("Expected three descending nonnegative singular values")
    t2, (probs, masses) = rank_two_biased(s[:2])
    if 2*(probs @ masses)[0]*s[2] <= t2:
        return t2, (probs, np.column_stack((masses, np.full(len(masses),s[2])))), 1, False

    scale = s[0]
    v = s / scale
    pairs = ((0,1),(0,2),(1,2))
    design = np.zeros((3,3))
    products = np.empty(3)
    for k,(i,j) in enumerate(pairs):
        design[k,[i,j]] = v[[j,i]]
        products[k] = v[i]*v[j]
    for size in (1,2,3):
        for active in combinations(range(3),size):
            indices = list(active)
            h = design[indices]
            # QR avoids squaring the condition number of the active constraints.
            basis, triangular = np.linalg.qr(h.T, mode="reduced")
            projection = np.linalg.solve(triangular.T,np.column_stack((products[indices],np.full(size,.5))))
            a,b = (basis @ projection).T
            k = 1 + 2*(a@b)
            discriminant = k*k - 4*(a@a)*(b@b)
            if discriminant < 0:
                continue
            t = 2*(a@a)/(k+np.sqrt(discriminant))
            multipliers = np.linalg.solve(triangular,projection[:,0]-t*projection[:,1])
            if multipliers.min() <= 0:
                continue
            u = h.T @ multipliers
            inactive = [k for k in range(3) if k not in active]
            lhs = products[inactive] - design[inactive]@u
            tolerance = 16*np.finfo(float).eps * (products[inactive] + t)
            if np.any(lhs > t/2 + tolerance):
                continue
            mean = v-u
            # The smaller incident mean can be tiny; read it from the binding equality.
            for k in active:
                i,j = pairs[k]
                mean[j] = (t/2+v[j]*u[i])/v[i]
            moment = np.outer(mean,mean) - np.outer(u,u)
            for i in range(3):
                moment[i,i] = mean[i]**2 + sum(u[j]**2 for j in range(3) if j != i)
            for k in active:
                i,j = pairs[k]
                moment[i,j] = moment[j,i] = t/2
            corrected = False
            if size == 2:
                i,j = pairs[next(iter(set(range(3))-set(indices)))]
                if moment[i,j] < 0:
                    # Tilt only in the two leaves; preserve both binding products.
                    center = 3-i-j
                    cross = mean[i]*mean[j]
                    moment[i,i] = mean[i]**2 + u[center]**2 + u[j]*cross/u[i]
                    moment[j,j] = mean[j]**2 + u[center]**2 + u[i]*cross/u[j]
                    moment[i,j] = moment[j,i] = 0.
                    corrected = True
            prob, x = _nonnegative_three_masses(moment,u,mean)
            return t*scale**2, (prob, scale*x), size, corrected
    raise ArithmeticError("No feasible rank-three active set")
