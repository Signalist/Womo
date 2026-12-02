"""Use two observed score contributions to adapt a bounded three-group audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import linprog

from joint_decode_data import read_weather
from native_risk import NUMERIC, solve_capped
from native_scout import nearest
from native_triplet import A, CHOICES, FIT, FULL_A, MASKS, OLD, PROJECTION, forecasts, geometry, prepare_pilot
from ndbc_deployment import COLUMNS, ROOT, fetch

LOCK = Path("configs/icml/native_bounded.json")
OUT = Path("results/icml")
TABLE = OUT/"native_bounded_weather_files.csv"
METHODS = ("independent", "static", "adaptive", "oracle", "static_oracle")
SIZE = len(MASKS)
EQUALITY = block_diag(A, A)
IDENTITY = np.eye(SIZE)


def solve_affine(loss, slope_loss, p, low, high, cap, method="highs-ds"):
    """Minimize the pilot's affine-law regret with every endpoint capped."""
    objective = np.stack([loss, slope_loss])
    objective -= (objective @ PROJECTION) @ A
    scale = np.max(np.abs(objective))
    if scale <= 1e-14*max(1.,np.max(np.abs(loss)),np.max(np.abs(slope_loss))):
        return p, np.zeros_like(p), 0.
    upper = np.tile(cap*p, 2)
    edge = np.block([[IDENTITY,np.diag(low)], [IDENTITY,np.diag(high)]])
    solved = linprog(
        objective.ravel()/scale,
        A_eq=EQUALITY, b_eq=np.r_[A@p,np.zeros(len(A))],
        A_ub=np.concatenate([edge,-edge]), b_ub=np.r_[upper,np.zeros(len(upper))],
        bounds=(None,None), method=method, options=NUMERIC,
    )
    if not solved.success:
        raise ArithmeticError(solved.message)
    delta = solved.x.reshape(2,SIZE)-np.stack([p,np.zeros_like(p)])
    delta -= (delta@A.T) @ PROJECTION.T
    at_edges = delta[0]+delta[1]*np.stack([low,high])
    relative = at_edges/p
    shrink = max(1.,float(-relative.min()),float(relative.max())/(cap-1.))
    delta /= shrink*(1.+1e-11)
    v,w = p+delta[0],delta[1]
    recovered = np.sum(objective*np.stack([v,w]))/scale
    deviation = abs(recovered-solved.fun)
    np.testing.assert_array_less(deviation,2e-7)
    return v,w,deviation


def parts(residuals, weights):
    contributions = residuals[:, :, MASKS]*weights[:, None]
    return contributions.reshape(*contributions.shape[:3],3,2).sum(axis=-1)


def regret(full, estimate):
    return np.where((estimate<=0.)!=(full[...,None]<=0.),np.abs(full[...,None]),0.)


def geometry_box(coefs, anchor, moment, low, high):
    p, weights, _ = geometry(coefs[...,None], moment)
    weights = weights[...,0]
    left = weights[:,None]*(low-anchor)[:,None, MASKS]
    right = weights[:,None]*(high-anchor)[:,None, MASKS]
    floor = np.minimum(left,right).reshape(-1,SIZE,3,2).sum(axis=-1)
    ceil = np.maximum(left,right).reshape(-1,SIZE,3,2).sum(axis=-1)
    low_gap = floor[...,0]-ceil[...,1]
    high_gap = ceil[...,0]-floor[...,1]
    scale = np.maximum(np.max(np.maximum(np.abs(low_gap),np.abs(high_gap)),axis=1),1e-12)
    return p, weights, low_gap/scale[:,None], high_gap/scale[:,None], scale


def fit_program(pilot_loss, slope_loss, p, low, high, cap):
    args = zip(pilot_loss,slope_loss,p,low,high,strict=True)
    answers = [solve_affine(*row,cap) for row in args]
    return tuple(map(np.asarray,zip(*answers)))


def plan(features, issued, anchor, moment, pilot, low, high, cap):
    coefs = -2.*(issued[:,:,0]-issued[:,:,2])/18.
    offsets = ((issued-anchor[...,None])**2).mean(axis=1)
    offset = offsets[:,0]-offsets[:,2]
    p, weights, d_low, d_high, scale = geometry_box(coefs,anchor,moment,low,high)
    draws = np.clip(anchor[:,None]+nearest(features,pilot),low,high)-anchor[:,None]
    learned_parts = parts(draws,weights)
    d = (learned_parts[...,0]-learned_parts[...,1])/scale[:,None,None]
    full = offset[:,None]+np.einsum("nki,ni->nk",draws,coefs)
    loss = regret(full,offset[:,None,None]+learned_parts.sum(axis=-1))
    cost = loss.mean(axis=1)
    slope_cost = np.mean(loss*d,axis=1)
    static = np.stack([solve_capped(c,ref,cap)[0] for c,ref in zip(cost,p,strict=True)])
    v,w,errors = fit_program(cost,slope_cost,p,d_low,d_high,cap)
    objective = np.einsum("ns,ns->n",v-static,cost)+np.einsum("ns,ns->n",w,slope_cost)
    np.testing.assert_array_less(objective,1e-9)
    return p,weights,offset,d_low,d_high,scale,static,v,w,errors


def score(features, issued, anchor, target, moment, pilot, bounds, cap):
    totals, maxima = {}, {}
    low, high = bounds
    for start in range(0,len(target),24):
        block = slice(start,start+24)
        p,weights,offset,d_low,d_high,scale,static,v,w,errors = plan(
            features[block],issued[block],anchor[block],moment,pilot,low,high,cap)
        # The only target input to the law in each possible first-two branch is
        # the difference of its two retained group contributions.
        reading_parts = parts((target[block]-anchor[block])[:,None],weights)[:,0]
        d = (reading_parts[...,0]-reading_parts[...,1])/scale[:,None]
        np.testing.assert_array_less(d_low-d,1e-12)
        np.testing.assert_array_less(d-d_high,1e-12)
        adaptive = v+w*d

        y = target[block]
        full_all = ((y[...,None]-issued[block])**2).mean(axis=1)
        full = full_all[:,0]-full_all[:,2]
        measured = offset[:,None]+reading_parts.sum(axis=-1)
        loss = regret(full,measured)
        v_star,w_star,_ = fit_program(loss,loss*d,p,d_low,d_high,cap)
        oracle = v_star+w_star*d
        static_oracle = np.stack([solve_capped(c,ref,cap)[0] for c,ref in zip(loss,p,strict=True)])
        laws = np.stack([p,static,adaptive,oracle,static_oracle])
        values = np.einsum("kns,ns->kn",laws,loss)
        np.testing.assert_array_less(values[3]-values[2],1e-9)
        np.testing.assert_array_less(values[3]-values[4],1e-9)
        np.testing.assert_array_less(values[1:]-cap*values[0],2e-12)

        change = laws-p
        mean = np.einsum("kns,ns->kn",laws,measured)
        variance = np.einsum("kns,ns->kn",change,(measured-full[:,None])**2)
        singles = float(np.max(np.abs(change@A[:7].T)))
        edges = v[:,None]+w[:,None]*np.stack([d_low,d_high],axis=1)
        max_edge = float(np.max(edges/p[:,None]))
        np.testing.assert_array_less(-1e-12,edges)
        np.testing.assert_array_less(max_edge,cap+1e-10)
        np.testing.assert_array_less([np.max(np.abs(mean-full)),np.max(np.abs(variance)),singles],
                                     [1e-11,1e-11,2e-12])
        np.testing.assert_array_less(-1e-12,laws)
        np.testing.assert_array_less(np.max(laws/p),cap+1e-10)
        pair_change = np.max(np.abs((adaptive-p)@FULL_A.T),axis=1)
        metrics = dict(zip(METHODS,values.sum(axis=1)))
        metrics.update(nonstatic_slope=np.count_nonzero(np.max(np.abs(w),axis=1)>1e-8),
                       changed_pairs=np.count_nonzero(pair_change>1e-8))
        for key,value in metrics.items():
            totals[key] = totals.get(key,0.)+float(value)
        checks = dict(mean=float(np.max(np.abs(mean-full))),variance=float(np.max(np.abs(variance))),
                      single=singles,pair_change=float(pair_change.max()), endpoint_ratio=max_edge,
                      lp_recovery=float(errors.max()))
        for key,value in checks.items():
            maxima[key] = max(maxima.get(key,0.),value)
    return {**{key:value/len(target) for key,value in totals.items()},
            **{f"max_{key}":value for key,value in maxima.items()}}


def station(job):
    key,path,fit,old,pilot,bounds,cap = job
    row = dict(group=key[0],source=f"{key[1]}-{key[2]}",sha256=sha256(path.read_bytes()).hexdigest(),
               windows=0,exclusion="")
    with gzip.open(path,"rt",encoding="ascii") as stream:
        if not set(COLUMNS).issubset(stream.readline().split()):
            return {**row,"exclusion":"missing meteorological column"}
    record = read_weather(path,*key)
    if not len(record.features):
        return {**row,"exclusion":"no complete window"}
    issued,anchor = forecasts(record,fit,old)
    covariance = np.asarray(old["moments"]["covariance"])[:18,:18]
    target = record.future[:,:18]
    if not np.all((target>=bounds[0]) & (target<=bounds[1])):
        raise ValueError(f"Archive eligibility violated the declared bounds for {key}.")
    return {**row,"windows":len(target),
            **score(record.features,issued,anchor,target,covariance,pilot,bounds,cap)}


def weather(config):
    for name,expected in config["parent_locks"].items():
        assert sha256((Path("configs/icml")/name).read_bytes()).hexdigest()==expected,name
    fit,old = [json.loads(path.read_text()) for path in (FIT,OLD)]
    pilot = prepare_pilot(fit,old)
    bounds = (np.asarray(config["raw_bounds"])-config["raw_center"])/config["raw_scale"]
    bounds = np.tile(bounds,(1,6))
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch,config["weather"]))
    jobs = [(key,path,fit,old,pilot,bounds,config["cap"])
            for key,path in zip(config["weather"],paths,strict=True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(station,jobs))
    with TABLE.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows,config)


def write(path,data):
    content = json.dumps(data,indent=2,allow_nan=False)+"\n"
    path.write_text(content)
    print(content,end="",flush=True)


def summarize(rows,config):
    valid = [r for r in rows if int(r["windows"])]
    groups = sorted({r["group"] for r in valid})
    keys = [*METHODS,"nonstatic_slope","changed_pairs"]
    pooled = np.stack([np.mean([[float(r[key]) for key in keys]
                                for r in valid if r["group"]==g],axis=0) for g in groups])
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = pooled[rng.integers(len(groups),size=(50_000,len(groups)))].mean(axis=1)
    average = dict(zip(keys,pooled.mean(axis=0).tolist()))
    ratios = {}
    for col,name in enumerate(METHODS[:2]):
        ratios[name] = dict(ratio=average["adaptive"]/average[name],
                            interval=np.quantile(draws[:,2]/draws[:,col],[.025,.975]).tolist(),
                            regions_improved=int(np.count_nonzero(pooled[:,2]<pooled[:,col])))
    oracle_extra = 1.-average["oracle"]/average["static_oracle"]
    limits = dict(independent=.995,static=.998)
    pass_gate = len(groups)>=6 and all(ratios[name]["ratio"]<=point and ratios[name]["interval"][1]<1.
                                     for name,point in limits.items())
    write(OUT/"native_bounded_weather.json",dict(scheduled=len(rows),eligible=len(valid),regions=len(groups),
          windows=sum(int(r["windows"]) for r in valid),cap=config["cap"],pooled=average,adaptive_to=ratios,
          posthoc_oracle_relative_gain_over_static=oracle_extra,
          primary_criterion_met=pass_gate,checks={key:max(float(r[key]) for r in valid)
                                               for key in valid[0] if key.startswith("max_")},
          exclusions={r["source"]:r["exclusion"] for r in rows if not int(r["windows"])}))


def controls():
    rng = np.random.default_rng(42017)
    fit_difference = 0.
    mean_error = 0.
    variance_error = 0.
    largest_pair_change = 0.
    for _ in range(32):
        probs = rng.dirichlet(np.ones(3),size=3)
        marginal = probs[np.arange(3),CHOICES]
        p = marginal.prod(axis=1)
        edges = np.sort(rng.uniform(-2.,2.,size=(3,3,2)),axis=-1)
        a,b,_ = [edges[g,CHOICES[:,g]] for g in range(3)]
        lo,hi = a[:,0]-b[:,1],a[:,1]-b[:,0]
        costs,interaction = rng.normal(size=(2,SIZE))
        v,w,_ = solve_affine(costs,interaction,p,lo,hi,1.25)
        v_alt,w_alt,_ = solve_affine(costs,interaction,p,lo,hi,1.25,method="highs-ipm")
        fit_difference = max(fit_difference,abs((v-v_alt)@costs+(w-w_alt)@interaction))
        for residual in rng.uniform(edges[...,0],edges[...,1],size=(64,3,3)):
            one,two,three = residual[np.arange(3),CHOICES].T
            score = one+two+three
            law = v+w*(one-two)
            mean_error = max(mean_error,abs((law-p)@score))
            variance_error = max(variance_error,abs((law-p)@((score-p@score)**2)))
            largest_pair_change = max(largest_pair_change,np.max(np.abs((law-p)@FULL_A.T)))
            np.testing.assert_allclose(law@A[:7].T,p@A[:7].T,rtol=0.,atol=1e-12)
            np.testing.assert_array_less(-1e-12,law)
            np.testing.assert_array_less(law,1.25*p+1e-12)
    np.testing.assert_array_less([fit_difference,mean_error,variance_error],[2e-7,1e-12,1e-12])
    assert largest_pair_change>1e-5

    signs = np.asarray(list(product((-1,1),repeat=3)))
    p = np.full(len(signs),1./len(signs))
    probabilities, losses = [],[]
    for orientation in (1.,-1.):
        a = np.array([-1.,1.])+orientation
        b = np.array([-1.,1.])-orientation
        c = 2.+orientation*np.array([-1.,1.])
        blocks = np.stack([a,b,c])/2.
        target = blocks.ravel()
        squared = ((target[:,None]-[-1.5,1.5])**2).mean(axis=0)
        true = squared[0]-squared[1]
        assert abs(true-2.)<1e-14
        observed = 2.*blocks[np.arange(3),(signs>0).astype(int)]
        measured = observed.sum(axis=1)
        np.testing.assert_allclose(measured,2.+signs[:,0]+signs[:,1]+orientation*signs[:,2])
        law = p*(1.+signs.prod(axis=1)*(observed[:,0]-observed[:,1])/16.)
        assert law.min()>=0. and np.max(law/p)<=1.25
        np.testing.assert_allclose((law-p)@np.column_stack([measured,measured**2]),0.,atol=1e-14)
        probabilities.append(law)
        losses.append(np.where(measured<0.,true,0.))
    probabilities,losses = np.asarray(probabilities),np.asarray(losses)
    binary = np.asarray([[1]*len(signs), *signs.T, signs[:,0]*signs[:,1],
                        signs[:,0]*signs[:,2], signs[:,1]*signs[:,2]])
    np.testing.assert_allclose(np.max(np.abs((probabilities-p)@binary.T)),1./16.,atol=1e-14)
    fixed = linprog(losses.mean(axis=0),A_eq=binary,b_eq=binary@p,bounds=(0.,None),method="highs-ipm")
    np.testing.assert_allclose([fixed.fun,np.mean((probabilities*losses).sum(axis=1))],
                               [.25,.21875],atol=1e-14,rtol=0.)
    write(OUT/"native_bounded_controls.json",dict(synthetic_programs=32,interior_moment_checks=2048,
          max_alternate_solver_difference=fit_difference,max_mean_error=mean_error,max_variance_error=variance_error,
          max_changed_pair=largest_pair_change,toy_best_static_regret=fixed.fun,
          toy_adaptive_regret=float(np.mean((probabilities*losses).sum(axis=1)))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("controls","weather","stats"))
    mode = p.parse_args().mode
    config = json.loads(LOCK.read_text())
    if mode=="controls":
        controls()
    elif mode=="weather":
        weather(config)
    else:
        with TABLE.open() as stream:
            summarize(list(csv.DictReader(stream)),config)


if __name__ == "__main__":
    main()
