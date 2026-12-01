"""Design-unbiased paired score verification with two independently sampled sites."""

import numpy as np

from joint_decode import MASKS
from native_menu import embedding
from native_slack import geometry


def anchors(moment):
    """One pilot conditional-mean map per source mask and source station."""
    cross = moment[:18, 18:]
    source = (moment[:18, :18], moment[18:, 18:])
    between = (cross.T, cross)
    output = np.zeros((2, len(MASKS), 18, 18))
    for k, (local, inter) in enumerate(zip(source, between)):
        ridge = 1e-6*np.trace(local)/len(local)
        for j, ids in enumerate(MASKS):
            solution = np.linalg.solve(local[np.ix_(ids,ids)]+ridge*np.eye(len(ids)), inter[:,ids].T)
            output[k,j][:,ids] = solution.T
    return output


def joint_errors(d, p, conditional):
    weights, *_ = geometry(d, p)
    known = embedding(weights)
    errors = known-d[:,None]
    one = np.broadcast_to(errors[0,:,None], (9,9,18,d.shape[-1]))
    two = np.broadcast_to(errors[1,None,:], (9,9,18,d.shape[-1]))
    # Source A's readings enter B's anchor, and conversely.
    from_a = -np.einsum("ijk,njo->inko", conditional[0], errors[1])
    from_b = -np.einsum("njk,ijo->inko", conditional[1], errors[0])
    pair = np.concatenate((one,two),axis=2).reshape(81,36,-1)/2
    change = np.concatenate((from_a,from_b),axis=2).reshape(81,36,-1)/2
    raw_weights = pair + d.reshape(36,-1)[None]/2
    draw = np.outer(*p).ravel()
    return draw, pair, change, raw_weights


def lift(draw, raw):
    return (raw*np.sqrt(draw)[:,None,None]).transpose(1,0,2).reshape(36,-1)


def cap_step(H, cross, extra, cap):
    """Largest step up to one allowed by the residual spectral cap."""
    vals, vec = np.linalg.eigh(H)
    slack = cap-vals
    scaled = (vec/np.sqrt(slack)).T
    linear = scaled@(cross+cross.T)@scaled.T
    square = scaled@extra@scaled.T
    positive, basis = np.linalg.eigh(square)
    root = (basis*np.sqrt(np.maximum(0,positive)))@basis.T
    companion = np.block([[linear,root],[root,np.zeros_like(root)]])
    return 1/max(1.,np.linalg.eigvalsh(companion)[-1])


def evaluate_pair(d, p, residual, moment, conditional):
    draw, pair, change, raw = joint_errors(d,p,conditional)
    F,Z=lift(draw,pair),lift(draw,change)
    H,C,G=F@F.T,F@Z.T,Z@Z.T
    baseline=np.linalg.eigvalsh(H)[-1]
    if baseline<=0:
        return np.zeros(3),np.zeros((81,2)),0.,0.,0.,1.,1.,0.
    price=np.trace(G)
    noise=np.sum(lift(draw,raw)**2)
    pilot_cov=np.sum(moment*C)
    pilot_var=np.sum(moment*G)
    proposed=float(np.clip(-pilot_cov/pilot_var,0,1)) if pilot_var>0 else 0.
    step=min(proposed,cap_step(H,C,G,1.01*baseline),
             np.sqrt(.01*noise/price) if price>0 else 1.)
    estimates=np.stack((pair,pair+step*change,pair+proposed*change))
    deviations=np.einsum("tmdo,d->tmo",estimates,residual.ravel())
    var=np.einsum("tmo,m,tmo->t",deviations,draw,deviations)
    observed_step=np.linalg.eigvalsh(H+step*(C+C.T)+step**2*G)[-1]/baseline
    observed_free=np.linalg.eigvalsh(H+proposed*(C+C.T)+proposed**2*G)[-1]/baseline
    np.testing.assert_allclose(np.einsum("m,tmo->to",draw,deviations),0.,atol=1e-10)
    assert observed_step<=1.01+5e-10 and step**2*price<=.01*noise+1e-12
    # Retain the full pair draw as both the causal/readout unit and replay oracle.
    err_cov=2*np.einsum("mo,m,mo->",np.einsum("mdo,d->mo",pair,residual.ravel()),draw,
                         np.einsum("mdo,d->mo",change,residual.ravel()))
    return var, deviations[1], step, step**2*price/noise, observed_free, observed_step, err_cov, proposed**2*price/noise
