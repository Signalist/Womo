"""Audit certified coupling against optimized independent inverse weighting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from native_exchange import optimize
from native_exchange_weather import members, station_table
from native_menu import error_matrix, probabilities
from native_menu_weather import scenario, sources
from native_slack import geometry
from native_slack_weather import read_locks


OUT=Path("results/icml")
TABLE=OUT/"native_product_sites.csv"
SUMMARY=OUT/"native_product.json"
FLOOR=1/300.
AXES=np.arange(18).reshape(2,3,3).transpose(0,2,1)


def energies(d, covariance):
    return np.stack([np.column_stack([
        np.einsum("nio,ij,njo->n",d[:,axis],covariance[np.ix_(axis,axis)],d[:,axis])
        for axis in group]) for group in AXES],axis=1)


def floored(weight, floor):
    root=np.sqrt(np.maximum(weight,0))
    m=len(root)
    if not root.any():
        return np.full(m,1/m)
    active=np.ones(m,dtype=bool)
    p=np.full(m,floor)
    while True:
        p[active]=(1-floor*(~active).sum())*root[active]/root[active].sum()
        low=active&(p<floor)
        if not low.any():
            return p
        active[low]=False
        p[low]=floor


def product(rms):
    marginal=np.stack([np.stack([floored(group,FLOOR) for group in block]) for block in rms])
    return (marginal[:,0,:,None]*marginal[:,1,None,:]).reshape(len(rms),9),marginal


def mean_geometry(D,M,p):
    w,H,c=geometry(D,p)
    cap=np.linalg.eigvalsh(H)[:,-1]
    noise=np.einsum("nj,njio,njio->n",p,w,w)
    cost=np.einsum("ij,nji->n",M,H)
    return w,H,c,cap,noise,cost


def worker(item):
    record, lock, old, row=item
    assert row["sha256"]==record.metadata["sha256"] and row["windows"]==record.metadata["observed"]
    n=row["windows"]
    status={k:row[k] for k in ("source","group","windows","sha256")}
    if not n:
        return status
    M,residual,d,_,_,_=scenario(record,lock,old)
    rms=energies(d,M)
    independent=probabilities(d,M)
    best,marginal=product(rms)
    w,H,interaction,cap,noise,pilot=mean_geometry(d,M,independent)
    w_pro,H_pro,_,cap_pro,noise_pro,pilot_pro=mean_geometry(d,M,best)

    gain_info=[optimize(p,h,c,M,.01) for p,h,c in zip(independent,H,interaction)]
    certified,lower,upper,_=map(np.asarray,zip(*gain_info))
    baseline_energy=np.stack([np.einsum("nio,ij,njo->n",d[:,ids],M[np.ix_(ids,ids)],d[:,ids])
                              for ids in (np.arange(9),np.arange(9,18))],axis=1).sum(axis=1)
    pilot_optimal=(np.sqrt(rms).sum(axis=2)**2).sum(axis=1)-baseline_energy
    found=(rms/marginal).sum(axis=(1,2))-baseline_energy
    np.testing.assert_allclose(pilot_pro,found,atol=1e-12,rtol=1e-9)
    np.testing.assert_allclose(np.mean(lower),row["mean_pilot_lower_bound"],rtol=2e-7,atol=1e-13)
    assert np.all(pilot_optimal<=pilot_pro+1e-12) and np.all(pilot_pro<=pilot+1e-12)

    error_old=error_matrix(w,d,independent)
    error_new=error_matrix(w_pro,d,best)
    a=np.sum((error_old.transpose(0,2,1) @ residual[:,:,None]).reshape(n,9,-1)**2,axis=2)
    b=np.sum((error_new.transpose(0,2,1) @ residual[:,:,None]).reshape(n,9,-1)**2,axis=2)
    certified_error=np.sum((error_matrix(w,d,certified).transpose(0,2,1) @ residual[:,:,None]).reshape(n,9,-1)**2,axis=2)
    np.testing.assert_allclose(certified_error.sum(axis=1).mean(),row["mse_certified"],rtol=3e-8,atol=1e-13)
    np.testing.assert_allclose(a.sum(axis=1).mean(),row["mse_independent"],rtol=1e-9,atol=1e-13)
    status.update({"mse_certified":float(certified_error.sum(axis=1).mean()),
                   "mse_fixed":float(a.sum(axis=1).mean()),"mse_opt_product":float(b.sum(axis=1).mean()),
                   "pilot_fixed":float(pilot.mean()),"pilot_opt_product":float(pilot_pro.mean()),
                   "pilot_unfloored":float(pilot_optimal.mean()),"pilot_certified":float((pilot-lower).mean()),
                   "calibration_better_windows":int((pilot-lower<pilot_optimal).sum()),
                   "max_opt_product_cap_over_fixed":float(np.max(cap_pro/cap)),
                   "max_opt_product_noise_over_fixed":float(np.max(noise_pro/noise)),
                   "mean_product_noise_over_fixed":float(np.mean(noise_pro/noise))})
    return status


def controls():
    rng=np.random.default_rng(10631)
    errors=[]
    for w in [np.array([0.,1.2,9.])]+list(np.exp(rng.normal(size=(23,3))*3)):
        w=w/np.max(w)
        p=floored(w,FLOOR)
        solved=minimize(lambda x:np.sum(w/x),np.full(3,1/3),
                        jac=lambda x:-w/x**2,bounds=[(FLOOR,1)]*3,
                        method="SLSQP",constraints={"type":"eq","fun":lambda x:x.sum()-1,
                                                   "jac":lambda x:np.ones(3)},
                        options={"ftol":1e-12,"maxiter":300})
        assert solved.success
        errors.append(abs(np.sum(w/p)-solved.fun))
    assert max(errors)<1e-8
    return max(errors)


def stats(frame):
    valid=frame[frame.windows>0]
    group=valid.groupby("group").mean(numeric_only=True)
    total=group.mean()
    rng=np.random.default_rng(987372)
    draw=rng.integers(len(group),size=(50_000,len(group)))
    mse=group[["mse_certified","mse_opt_product"]].to_numpy()[draw].mean(axis=1)
    rmse={m:float(np.sqrt(total[f"mse_{m}"])) for m in ("fixed","opt_product","certified")}
    delta=np.sqrt(mse[:,0]/mse[:,1])
    d={"sites":len(valid),"windows":int(valid.windows.sum()),"regions":len(group),
       "rmse":rmse,"certified_over_opt_product":rmse["certified"]/rmse["opt_product"],
       "resampling_interval":np.quantile(delta,[.025,.975]).tolist(),
       "regions_improved":int((group.mse_certified<group.mse_opt_product).sum()),
       "mean_pilot_costs":{m:float(total[f"pilot_{m}"]) for m in ("fixed","opt_product","unfloored","certified")},
       "certified_below_unfloored_product_windows":int(valid.calibration_better_windows.sum()),
       "max_opt_product_cap_over_fixed":float(valid.max_opt_product_cap_over_fixed.max()),
       "max_opt_product_noise_over_fixed":float(valid.max_opt_product_noise_over_fixed.max()),
       "mean_product_noise_over_fixed":float(total.mean_product_noise_over_fixed),
       "independent_numerical_control_error":float(controls())}
    text=json.dumps(d,indent=2,allow_nan=False)+"\n"
    SUMMARY.write_text(text)
    print(text,end="")


def test():
    fitted,old=read_locks()
    saved=pd.read_csv(station_table("weather"),float_precision="round_trip").set_index("source",drop=False)
    data=sources(members())
    jobs=[(r,fitted,old,saved.loc[r.metadata["source"]].to_dict()) for r in data]
    with ProcessPoolExecutor(max_workers=4) as pool:
        cases=list(pool.map(worker,jobs))
    frame=pd.DataFrame(cases)
    frame.to_csv(TABLE,index=False)
    stats(frame)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("test","stats"))
    if parser.parse_args().mode=="test":
        test()
    else:
        stats(pd.read_csv(TABLE,float_precision="round_trip"))
