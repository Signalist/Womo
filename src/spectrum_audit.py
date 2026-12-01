"""Independent moment optimization, finite covariance enumeration and spectrum checks."""
import argparse
from itertools import combinations,product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from acoustic_audit import native_minimax
from channel_spectrum import (exact_moments,finite_atoms,lifted,lower_attaining,
                              sample_channel,spectrum_bounds,spiked)

OUT = Path("results/icml")


def rank_three_optimum(s,noise_bound=None):
    import cvxpy as cp
    s = np.array(s,dtype=float)
    if len(s)!=3:
        raise ValueError("Four-dimensional augmented moments are exact for rank three")
    t = cp.Variable()
    total,mean,signed,absolute = 0,0,0,0
    constraints = []
    for orthant in product((-1,1),repeat=3):
        signs = np.diag(orthant)
        moment = cp.Variable((4,4),symmetric=True)
        constraints.extend([moment>>0,moment>=0])
        total += moment[0,0]
        mean += signs@moment[1:,0]
        signed += signs@moment[1:,1:]@signs
        absolute += moment[1:,1:]
    constraints.extend([total==1,mean==s,t*np.eye(3)-(signed-np.outer(s,s))>>0])
    for i,j in combinations(range(3),2):
        constraints.extend([absolute[i,j]+signed[i,j]<=t,absolute[i,j]-signed[i,j]<=t])
    if noise_bound is not None:
        constraints.append(cp.sum(absolute)<=noise_bound)
    problem = cp.Problem(cp.Minimize(t),constraints)
    problem.solve(solver="CLARABEL",tol_gap_abs=1.e-8,tol_feas=1.e-9,tol_gap_rel=1.e-8)
    if problem.status not in ("optimal","optimal_inaccurate"):
        raise RuntimeError(problem.status)
    return float(t.value),problem.status


def optimize():
    rows = []
    spectra = [(1.,.5,.02),(1.,.5,.25),(1.,.5,.35),(1.,.55,.5),(1.,1.,1.),(1.,.12,.1)]
    for s in spectra:
        lower,upper = spectrum_bounds(s)
        value,status = rank_three_optimum(s)
        if not lower-2e-6<=value<=upper+2e-6:
            raise ValueError("Rank-three moment solution violates an analytical bound")
        design = lower_attaining(s)
        if design is not None:
            np.testing.assert_allclose(value,exact_moments(*design)[0],atol=2e-6,rtol=2e-6)
        if s[-1]>s[1]/2:
            assert value>s[0]*s[1]+1.e-5
        rows.append(dict(problem="unrestricted",s1=s[0],s2=s[1],s3=s[2],
                  theta=np.nan,noise_bound=np.nan,lower=lower,upper=upper,numerical=value,status=status))
    s = np.array([1.,.2,.2])
    for theta in np.linspace(np.arctan(1/np.sqrt(2)),np.pi/4,6):
        risk,noise = exact_moments(*spiked(s,theta))
        value,status = rank_three_optimum(s,noise_bound=noise)
        np.testing.assert_allclose(value,risk,atol=2e-5)
        rows.append(dict(problem="noise-constrained",s1=s[0],s2=s[1],s3=s[2],theta=theta,noise_bound=noise,
                   lower=risk,upper=risk,numerical=value,status=status))
    pd.DataFrame(rows).to_csv(OUT/"spectrum_conic.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def acoustic_spectra():
    data=pd.read_csv(OUT/"acoustic_windows.csv.gz")
    data=data[(data.cell==11)&(data.design=="native_minimax")].sort_values("start")
    results=[]
    for row in data.itertuples():
        s=np.array([row.s1,row.s2,row.s3])
        normalized=s/s[0]
        lo,hi=spectrum_bounds(normalized)
        extended=lower_attaining(normalized) is not None
        if row.certified:
            value=normalized[1]
            origin="threshold"
        else:
            value,_=rank_three_optimum(normalized)
            origin="moment program"
        assert lo-2e-6<=value<=hi+2e-6
        if extended:
            np.testing.assert_allclose(value,lo,atol=2e-6)
        results.append(dict(start=row.start,half_threshold=row.certified,other_lower_attainable=extended,
            normalized_lower=lo,normalized_lifted=hi,normalized_optimum=value,calculation=origin,
            relative_to_first_two=value/normalized[1]))
    df=pd.DataFrame(results)
    df.to_csv(OUT/"acoustic_spectra.csv",index=False)
    print(df.groupby("half_threshold").relative_to_first_two.agg(["count","min","max"]))


def check():
    rng = np.random.default_rng(74061)
    count = 0
    worst = 0.
    for rank in range(1,8):
        for trial in range(12):
            s = np.sort(rng.uniform(.02,1.,size=rank))[::-1]
            if rank>2 and trial%3==0:
                s[2:] *= .5*s[1]/s[2]
            lower,upper = spectrum_bounds(s)
            designs = [(lifted(s),upper)]
            extra = lower_attaining(s)
            if extra is not None: designs.append((extra,lower))
            for (prob,x),target in designs:
                pp,xx = finite_atoms(prob,x)
                flat = xx.reshape(len(pp),-1)
                error = flat-np.diag(s).ravel()
                np.testing.assert_allclose(pp@error,0.,atol=1.e-13)
                cov = error.T@(pp[:,None]*error)
                value = np.linalg.eigvalsh(cov)[-1]
                worst = max(worst,abs(value-target))
                np.testing.assert_allclose(value,target,atol=1.e-12)
                np.testing.assert_allclose(exact_moments(prob,x),[target,pp@np.square(flat).sum(axis=1)],atol=1e-12)
                count+=1
            np.testing.assert_allclose(exact_moments(*lifted(s))[1],s.sum()**2)
    for m in range(2,8):
        s = np.r_[5.,np.ones(m)]
        for angle in np.linspace(np.arctan(1/np.sqrt(m)),np.pi/4,7):
            prob,x = spiked(s,angle)
            t = 10/(1+np.sin(2*angle)/np.sqrt(m))
            noise = s.sum()**2+t*(np.cos(angle)-np.sqrt(m)*np.sin(angle))**2
            np.testing.assert_allclose(exact_moments(prob,x),[t,noise],rtol=1e-13,atol=1e-12)
    d = rng.normal(size=(8,4))
    u,s,vh = np.linalg.svd(d,full_matrices=False)
    expected = np.zeros_like(d)
    prob,x = lifted(s)
    for _ in range(10000):
        q,weights = sample_channel(u,vh,prob,x,rng)
        np.testing.assert_allclose(q@q,1.)
        expected += np.outer(weights,q)
    assert np.linalg.norm(expected/10000-d)/np.linalg.norm(d)<.05
    # A separate constrained optimizer sees only the native-channel covariance definition.
    for norm in (np.array([1.,1.,1.]),np.array([6.,2.,1.]),np.array([1.,3.]),np.array([.8,1.,.7,.75])):
        def risk(p):
            return np.linalg.eigvalsh(np.diag(norm**2/p)-np.outer(norm,norm))[-1]
        p = native_minimax(norm)
        certified = 2*norm.max()*np.sqrt((norm**2).sum()-norm.max()**2) if 2*norm.max()**2>(norm**2).sum() else (norm**2).sum()
        np.testing.assert_allclose(risk(p),certified)
        for start in (np.ones(len(norm))/len(norm),rng.dirichlet(np.ones(len(norm)))):
            solution = minimize(risk,start,method="SLSQP",bounds=[(1e-8,1.)]*len(norm),
                                constraints={"type":"eq","fun":lambda p:p.sum()-1},options={"maxiter":500,"ftol":1e-11})
            assert solution.fun>=certified-2e-6
    report=dict(finite_covariances=count,largest_absolute_covariance_error=worst,spiked_frontier_points=42,
                native_numerical_comparisons=8,rectangular_measurement_samples=10000)
    (OUT/"spectrum_checks.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("optimize","check","acoustic"))
    {"optimize":optimize,"check":check,"acoustic":acoustic_spectra}[p.parse_args().stage]()
