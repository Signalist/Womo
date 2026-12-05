"""Joint calibration with point and uniform pressure-cap distributions."""

import argparse
from collections import defaultdict
from functools import partial
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from commission_information import placement_value
from overlap_regret import sections
from precision_placement import reference_panel
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, FREE, SINGLE, flow, optimize_path, write_rows
from saigup_meter_error import PairEnvelope, bounds
from spe10_commission import M, TRAIN, fields, network

CAPS = {"point2": (2.,2.), "uniform1-3": (1.,3.), "uniform0-4": (0.,4.),
        "point8": (8.,8.), "uniform0-16": (0.,16.)}
ERRORS = (.0025, .01)
LAYERS = (3,9,19,31,47,57,71,81)
HOLDOUT = tuple(combinations(range(8),6))
KINDS = (FREE,SINGLE,DOUBLE)
assert len(TRAIN)==24 and len(HOLDOUT)==28


def panels(archive):
    yield from sections(archive)
    raw = fields(archive)
    for layer in LAYERS:
        yield "new-spatial", "SPE10", str(layer), partial(network,raw,(layer,178,16))


def pass_share(high, caps):
    lo, hi = caps
    if lo==hi:
        return (high < hi).astype(float)
    return np.clip((hi-high)/(hi-lo),0,1)


def decision_share(low, high, caps):
    lo, hi = caps
    if lo==hi:
        return pass_share(high,caps)+(low>lo)
    return pass_share(high,caps)+np.clip((low-lo)/(hi-lo),0,1)


def pressure_cuts(lower, upper, ratio):
    """Convert energy interval endpoints to normalized pressure-cap increments."""
    guard = (2e-9*M**2) * ratio
    # In the local decoder only the lower bound uses the nominal pressure.
    reject = (M**2)*lower/(2-lower/ratio) - guard
    passed = (M**2)*upper + guard
    assert np.all(2-lower/ratio > 0) and np.all(reject <= passed)
    return reject, passed


def coupling_bounds(left, right, caps):
    score = pass_share(left[:,None]+right[None,:],caps)
    ix, low = linear_sum_assignment(score)
    _, high = linear_sum_assignment(score, maximize=True)
    return score[ix,low].mean(), score[ix,high].mean()


def hinge_bounds(left, right, caps):
    first, last = caps
    width = last-first
    same = np.sort(left)+np.sort(right)
    reverse = np.sort(left)+np.sort(right)[::-1]
    centre = (last-left.mean()-right.mean())/width
    delayed = [np.maximum(s-last,0).mean()/width for s in (reverse,same)]
    early = [np.maximum(first-s,0).mean()/width for s in (reverse,same)]
    return max(0.,centre+delayed[0]-early[1]), min(1.,centre+delayed[1]-early[0])


def verify_pairings():
    rng = np.random.default_rng(20261205)
    for size in range(2,7):
        for caps in CAPS.values():
            a,b = rng.uniform(0,6,(2,size))
            truth = [pass_share(a+b[list(p)],caps).mean() for p in permutations(range(size))]
            np.testing.assert_allclose(coupling_bounds(a,b,caps),(min(truth),max(truth)),atol=2e-14)
            if caps[0] < caps[1]:
                lo,hi = hinge_bounds(a,b,caps)
                assert lo-1e-13 <= min(truth) <= max(truth) <= hi+1e-13


def calibration(q, ratio, error, caps):
    factor = (1+error)/(1-error)
    masses = (None,q,np.column_stack((q[:,:-1]+q[:,1:],np.zeros(len(q)))))
    uppers = (np.ones_like(q), *(np.minimum(1.,factor*z)**2 for z in masses[1:]))
    single = (q/factor)**2
    zero = np.zeros_like(q)
    lowers = (zero,single,zero)
    full = np.zeros((M,3,3))
    lower, upper = full.copy(), full.copy()
    intervals = []
    for i in range(M):
        for current in KINDS:
            if i+max(1,current)>M:
                continue
            internal = 0.
            if current==DOUBLE:
                lower_cut, upper_cut = pressure_cuts((masses[DOUBLE][:,i]/factor)**2/2,uppers[DOUBLE][:,i],ratio)
                internal = decision_share(lower_cut,upper_cut,caps).mean()
            for previous in KINDS:
                j = i-max(1,previous)
                if i and j<0:
                    continue
                if not i:
                    lower[i,previous,current] = upper[i,previous,current] = full[i,previous,current] = internal
                    continue
                elo = lowers[previous][:,j]+lowers[current][:,i]
                ehi = uppers[previous][:,j]+uppers[current][:,i]
                low_cut, high_cut = pressure_cuts(elo,ehi,ratio)
                reward = decision_share(low_cut,high_cut,caps).mean()
                full[i,previous,current] = internal+reward
                if previous==current==DOUBLE:
                    a = (M**2)*uppers[previous][:,j]
                    b = (M**2)*uppers[current][:,i]+(2e-9*M**2)*ratio
                    lo, hi = coupling_bounds(a,b,caps)
                    hinge_lo, hinge_hi = hinge_bounds(a,b,caps) if caps[0]<caps[1] else (lo,hi)
                    assert hinge_lo-1e-12 <= lo <= reward+1e-12 and reward <= hi+1e-12 <= hinge_hi+2e-12
                    intervals.append((i,lo,hi,reward,hinge_lo,hinge_hi))
                else:
                    lo = hi = reward
                lower[i,previous,current],upper[i,previous,current] = internal+lo,internal+hi
    return full,lower,upper,intervals


def select(terms):
    def reward(i, previous, current):
        return 1.5*terms[i,previous,current]-bool(current)

    plans = [optimize_path(M,b,KINDS[1:],reward)[2] for b in range(9)]
    return min(plans,key=lambda g:(round(-utility(terms,g),12),len(g),-sum(len(x)==1 for x in g),g))


def utility(terms,layout):
    return placement_value(terms,layout,1)/2


def regret_bounds(lower,upper,layout):
    competing = upper.copy()
    for left,right in zip(layout,layout[1:]):
        if len(left)==len(right)==2 and left[-1]+1==right[0]:
            i = right[0]
            competing[i,DOUBLE,DOUBLE] = lower[i,DOUBLE,DOUBLE]
    return utility(competing,select(competing))-utility(lower,layout)


def lock(archive,out):
    verify_pairings()
    plans, intervals, layouts = [], [], []
    for cohort,family,section,make_net in panels(archive):
        key = cohort,family,section
        rows = [flow(make_net(b)) for b in TRAIN]
        r = make_net(TRAIN[0])[-1]
        p,q = map(np.array,zip(*rows,strict=True))
        selected = []
        for error in ERRORS:
            point = None
            for name,caps in CAPS.items():
                full,low,high,rest = calibration(q,p/r,error,caps)
                complete,mid = select(full),select((low+high)/2)
                if name=="point2":
                    point = mid
                policy = {"complete":complete,"unlinked-midpoint":mid,"fixed-point2":point}
                robust = regret_bounds(low,high,mid)
                regret = utility(full,complete)-utility(full,mid)
                assert -1e-10 <= regret <= robust+1e-10
                intervals.extend((*key,error,name,*row) for row in rest)
                layouts.append((*key,error,name,len(complete),len(mid),int(complete==mid),regret,robust))
                selected.append((error,name,policy))
        plans.append((*key,selected))
    (out/"cap-averaging-lock.json").write_text(json.dumps(plans,separators=(",",":"))+"\n")
    write_rows(out/"cap-averaging-intervals.csv",
               "cohort family section error setting boundary exact_lo exact_hi true_score hinge_lo hinge_hi",intervals)
    write_rows(out/"cap-averaging-calibration.csv",
               "cohort family section error setting complete_meters unlinked_meters equal_layout "
               "actual_local_regret safe_local_regret",layouts)


def grade_report(envelope, readings, error, union, ratio, truth, caps):
    e0,e1 = envelope.energy(*bounds(readings,error,"relative",union))
    low,high = pressure_cuts(e0,e1,ratio)
    assert np.all((high >= truth.max(axis=-1)-1e-9) | (high >= caps[1]))
    assert np.all((low <= truth.min(axis=-1)+1e-9) | (low <= caps[0]))
    certified = decision_share(low,high,caps)
    assert np.all((0<=certified)&(certified<=1.+1e-12))
    return certified.sum(axis=1)


def grade(archive,out):
    locked = json.loads((out/"cap-averaging-lock.json").read_text())
    pressure_rows, service = [], []
    for data, frozen in zip(panels(archive),locked,strict=True):
        cohort,family,section,make_net = data
        key = cohort,family,section
        assert list(key)==frozen[:3]
        p,q,r,refs,_,_ = reference_panel(make_net,HOLDOUT)
        truth = (refs-p[:,None,None])*M**2/r[:,None,None]
        tags = [(*key,"-".join(map(str,b))) for b in HOLDOUT]
        pressure_rows.extend((*tag,j,p[i],r[i],*refs[i,j])
                             for i,tag in enumerate(tags) for j in range(M-1))
        for error,name,policies in frozen[-1]:
            caps = CAPS[name]
            cache = {}
            for rule,groups in policies.items():
                groups = tuple(map(tuple,groups))
                if groups not in cache:
                    envelope = PairEnvelope(M,groups)
                    values = np.column_stack([q[:,g].sum(axis=1) for g in groups]) if groups else q[:,:0]
                    args = (p[:,None]/r[:,None],truth,caps)
                    w = grade_report(envelope,values,error,True,*args)
                    centered = grade_report(envelope,values,error,False,*args)
                    achieved = np.minimum.reduce([centered,*(grade_report(envelope,values*d,error,False,*args)
                                                  for d in (1-error,1+error))])
                    exact_upper = len(groups)+1.5*(M-1-w)
                    lower = len(groups)+1.5*(M-1-achieved)
                    central = len(groups)+1.5*(M-1-centered)
                    assert np.all(central<=lower+1e-12) and np.all(lower<=exact_upper+1e-12)
                    cache[groups] = lower,exact_upper,central
                lower,upper,center = cache[groups]
                service.extend((*tag,error,name,rule,len(groups),*values)
                               for tag,values in zip(tags,zip(lower,upper,center,strict=True),strict=True))
    write_rows(out/"cap-averaging-pressure.csv",
               "cohort family section banks target p_nominal resistance fixed_head fixed_flux",pressure_rows)
    write_rows(out/"cap-averaging-service.csv",
               "cohort family section banks error setting rule meters worst_cost_lower worst_cost_upper centered_cost",
               service)
    bins = defaultdict(lambda: np.zeros(3))
    for co,fam,sect,banks,e,c,rule,meters,*costs in service:
        bins[co,fam,e,c,rule] += costs
    write_rows(out/"cap-averaging-cost.csv",
               "cohort family error setting rule worst_cost_lower worst_cost_upper centered_cost",
               [(*key,*x) for key,x in sorted(bins.items())])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("lock","grade"))
    parser.add_argument("archive",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT)
    args=parser.parse_args()
    {"lock":lock,"grade":grade}[args.mode](args.archive,args.output)
