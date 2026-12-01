"""Shared vector-contrast decoding under exact native readout variance."""

import numpy as np

from joint_decode import MASKS, fit_fixed_decoder, inverse_probability_weights
from native_minimax import block_spectrum
from spectral_guard import spectral_step


def probabilities(contrast, covariance):
    axes = np.arange(18).reshape(2, 3, 3).transpose(0, 2, 1)
    rms = []
    for group in axes:
        energies = [np.einsum("nio,ij,njo->n", contrast[:, idx], covariance[np.ix_(idx, idx)],
                              contrast[:, idx]) for idx in group]
        mass = np.sqrt(np.maximum(0., np.column_stack(energies)))
        total = mass.sum(axis=1, keepdims=True)
        rms.append(.99*np.divide(mass,total,where=total>0,out=np.full_like(mass,1/3))+.01/3)
    return (rms[0][:,:,None]*rms[1][:,None,:]).reshape(len(contrast),9)


def embedding(weights):
    full = np.zeros((len(weights),len(MASKS),18,weights.shape[-1]))
    for j,ids in enumerate(MASKS):
        full[:,j,ids,:] = weights[:,j]
    return full


def error_matrix(weights, contrast, p):
    full = embedding(weights) - contrast[:,None]
    return (full*np.sqrt(p)[:,:,None,None]).transpose(0,2,1,3).reshape(len(p),18,-1)


def projection(base, saturated, p, inverse_factors, direction, outputs, lead):
    """Project the vector decoder onto its feasible linear directions."""
    count, width = MASKS.shape
    columns = count*width*outputs
    dim, span = saturated.shape
    mean = np.zeros((outputs,dim,columns))
    local = np.zeros((count,outputs,span,columns))
    cross = np.zeros((span,dim,columns))
    root = np.sqrt(p)
    extremal = (saturated.T@base/np.sqrt(lead)).reshape(span,count,outputs)
    for j,ids in enumerate(MASKS):
        inverse = inverse_factors[j]
        local_rows = saturated[ids].T@inverse
        for k in range(outputs):
            block = slice((j*outputs+k)*width, (j*outputs+k+1)*width)
            mean[k,ids,block] = root[j]*inverse
            local[j,k,:,block] = local_rows
            cross[:,ids,block] = extremal[:,j,k,None,None]*inverse[None]
    A = np.vstack([mean.reshape(-1,columns),local.reshape(-1,columns),cross.reshape(-1,columns)])
    norm = np.linalg.norm(A,axis=1)
    keep = norm > 1e-13*np.max(norm)
    _, values, right = np.linalg.svd(A[keep]/norm[keep,None],full_matrices=False)
    rows = right[values>1e-11*values[0]]
    return direction-rows.T@(rows@direction)


def rigidity(contrast, p, state):
    """Sufficient rank certificate that no same-marginal coupling can move."""
    outputs = contrast.shape[-1]
    if outputs < 2:
        return np.zeros(len(contrast), dtype=bool)
    result = []
    for d, probability, v in zip(contrast,p,state):
        first_group = int(np.linalg.norm(v[9:]) > np.linalg.norm(v[:9]))
        edge = probability.reshape(3,3)
        frozen = edge.sum(axis=1-first_group)
        axes = (9*first_group+np.arange(9)).reshape(3,3).T
        witness = np.einsum("nmo,nm->no",d[axes],v[axes])/frozen[:,None]
        singular = np.linalg.svd(witness[:-1]-witness[-1],compute_uv=False)
        other_axes = (9*(1-first_group)+np.arange(9)).reshape(3,3).T
        opposite = np.linalg.svd(d[other_axes],compute_uv=False)
        result.append(bool(singular[-1]>1e-8*singular[0] and
                           np.all(opposite[:,-1]>1e-8*opposite[:,0]) and d[other_axes].shape[1]>=outputs))
    return np.asarray(result)


def solve(contrast, p, covariance):
    outputs = contrast.shape[-1]
    baseline = np.stack([inverse_probability_weights(contrast[:,:,o],p) for o in range(outputs)],axis=-1)
    metric = covariance+.05*np.trace(covariance)/len(covariance)*np.eye(len(covariance))
    unrestricted = np.stack([fit_fixed_decoder(contrast[:,:,o],p,metric) for o in range(outputs)],axis=-1)
    factors = np.stack([np.linalg.cholesky(metric[np.ix_(ids,ids)]).T for ids in MASKS])
    inverse = np.linalg.solve(factors,np.broadcast_to(np.eye(len(MASKS[0])),factors.shape))
    root = np.sqrt(p)
    direction = np.einsum("jai,njio,nj->njoa",factors,unrestricted-baseline,root).reshape(len(p),-1)
    errors = error_matrix(baseline,contrast,p)
    eig,basis = block_spectrum(errors)
    guarded = baseline.copy()
    steps = np.zeros(len(p))
    for i,(values,axes,base) in enumerate(zip(eig,basis,errors)):
        lead = values[-1]
        if lead<=0:
            continue
        active = lead-values <= 1e-10*lead
        projected = projection(base,axes[:,active],p[i],inverse,direction[i],outputs,lead)
        change = np.einsum("jai,joi->jao",inverse,projected.reshape(len(MASKS),outputs,-1))
        dense = embedding(change[None])[0].transpose(1,0,2).reshape(18,-1)
        steps[i] = spectral_step(values,axes,base,dense,~active)
        guarded[i] += steps[i]*change/root[i,:,None,None]
    dense = embedding(guarded)
    np.testing.assert_allclose((dense*p[:,:,None,None]).sum(axis=1),contrast,atol=1e-11,rtol=1e-11)
    H = error_matrix(guarded,contrast,p)
    worst = np.linalg.eigvalsh(H@H.transpose(0,2,1))[:,-1]
    np.testing.assert_allclose(worst,eig[:,-1],atol=1e-20,rtol=5e-10)
    return baseline,unrestricted,guarded,steps,rigidity(contrast,p,basis[:,:,-1])
