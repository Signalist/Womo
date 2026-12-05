"""Measure the remaining value of flow reports after a nominal-pressure gate."""

import argparse
import csv
from collections import defaultdict
from functools import partial
from itertools import combinations, permutations, product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from aquifer_commission import plates
from commission_information import placement_value
from precision_placement import reference_panel
from saigup_inlet import ROOT
from saigup_layout_transfer import DOUBLE, FREE, SINGLE, flow, optimize_path, write_rows
from saigup_meter_error import PairEnvelope, bounds
from spe10_commission import M, TEST, TRAIN, assemble_plate, fields, network

LAYERS = (5,11,21,28,36,46,55,63,70,76,80,82)
REPLICATION_LAYERS = (0,8,16,29,35,42,49,59,66,73,79,84)
SEVEN = tuple(combinations(range(8),7))
SETS = {"three-open": TEST,"seven-open": SEVEN}
FLOW_ERROR = .0025
SETTINGS = tuple(product(("absolute25","absolute50","absolute75"),(0.,.0025))) + (("relative",0.),)
KINDS = (FREE,SINGLE,DOUBLE)
ALLOWANCE = 2/M**2


def sections(archive, replicate):
    raw = fields(archive)
    layers, y, x = (REPLICATION_LAYERS,80,3) if replicate else (LAYERS,150,32)
    for k in layers:
        yield "SPE10", str(k), partial(network,raw,(k,y,x))
    if not replicate:
        for family,name,gx,gy in plates(origin_divisor=4):
            yield family,name,partial(assemble_plate,gx,gy)


def filename(replicate, name):
    part = "replication-" if replicate else ""
    return f"absolute-headroom-{part}{name}"


def pressure_limits(a0,a1,elo,ehi):
    """P/r interval from an interval on nominal P/r and on affected flow energy."""
    u = np.minimum(a1,1.)
    energy_limit = u**2+np.minimum(u,1-u)**2
    valid_low = np.maximum(a0,elo)
    low = valid_low/(1-elo/(2*valid_low))
    high = a1+np.minimum(ehi,energy_limit)
    guard = 2e-9*a1
    return low-guard,high+guard


def verdict(lo,hi,cap):
    return np.where(hi<cap,1,np.where(lo>cap,-1,0))


def gate(p0,p1,cap):
    return verdict(*pressure_limits(p0,p1,0.,1.),cap)


def intersecting_scores(left,right,threshold):
    cross = (left[:,None]+right[None,:] < threshold[None,:]).astype(int)
    rows,low = linear_sum_assignment(cross)
    _,high = linear_sum_assignment(cross,maximize=True)
    return cross[rows,low].mean(),cross[rows,high].mean()


def check_assignment():
    rng = np.random.default_rng(631)
    for n in range(2,7):
        a,b,h = rng.uniform(0,2,(3,n))
        e = [np.mean(a[list(order)]+b<h) for order in permutations(range(n))]
        assert intersecting_scores(a,b,h)==(min(e),max(e))


def local_intervals(p,q,cap,error):
    lower,upper = bounds(p,error,"relative",True)
    pressure_gate = gate(lower,upper,cap)
    active = pressure_gate==0
    n = len(p)
    exact = np.zeros((M,3,3))
    low,high = exact.copy(),exact.copy()
    if not active.any():
        return exact,low,high,pressure_gate
    a,b,h = lower[active],upper[active],cap[active]
    q = q[active]
    t = (1+FLOW_ERROR)/(1-FLOW_ERROR)
    two = np.column_stack((q[:,:-1]+q[:,1:],np.zeros(len(q))))
    a2 = np.minimum(1.,t*two)**2
    top = (np.ones_like(q),np.minimum(1.,t*q)**2,a2)
    bottom = (np.zeros_like(q),(q/t)**2,np.zeros_like(q))

    def actual(elo,ehi):
        return np.count_nonzero(verdict(*pressure_limits(a,b,elo,ehi),h))/n

    for i in range(M):
        for current in KINDS:
            if i+max(1,current)>M:
                continue
            internal = actual((two[:,i]/t)**2/2,a2[:,i]) if current==DOUBLE else 0.
            for previous in KINDS:
                left = i-max(1,previous)
                if i and left<0:
                    continue
                if not i:
                    exact[i,previous,current] = low[i,previous,current] = high[i,previous,current] = internal
                    continue
                score = actual(bottom[previous][:,left]+bottom[current][:,i],top[previous][:,left]+top[current][:,i])
                lo = hi = score
                if previous==current==DOUBLE:
                    lo,hi = intersecting_scores(a2[:,left],a2[:,i],h-b-2e-9*b)
                    assert abs(np.count_nonzero(a2[:,left]+a2[:,i]<h-b-2e-9*b)/n-score)<1e-12
                    lo,hi = lo*len(a)/n,hi*len(a)/n
                    assert lo-1e-12<=score<=hi+1e-12
                exact[i,previous,current],low[i,previous,current],high[i,previous,current] = (
                    internal+score,internal+lo,internal+hi)
    return exact,low,high,pressure_gate


def select(terms, cost):
    def reward(i,prev,current):
        return 1.5*terms[i,prev,current] - cost*bool(current)
    scores = [optimize_path(M,k,KINDS[1:],reward) for k in range(9)]
    return min(scores,key=lambda x:(round(-x[0],12),len(x[2]),-x[1],x[2]))[2]


def caps_for(setting, declared, p):
    if setting=="relative":
        return p+ALLOWANCE
    return np.full(len(p),declared)


def lock(archive,out,replicate):
    check_assignment()
    locked,measurements = [],[]
    for family,name,make_net in sections(archive,replicate):
        r = make_net(TRAIN[0])[-1]
        p,q = map(np.array,zip(*(flow(make_net(b)) for b in TRAIN),strict=True))
        ratio = p/r
        levels = {f"absolute{k}":float(np.percentile(ratio,k)+ALLOWANCE) for k in (25,50,75)}
        plans = []
        for region,error in SETTINGS:
            if replicate and region != "absolute50":
                continue
            cap = levels.get(region)
            target = caps_for(region,cap,ratio)
            full,low,high,done = local_intervals(ratio,q,target,error)
            active = np.mean(done==0)
            linked = select(full,active)
            midpoint = select((low+high)/2,active)
            measurements.append((family,name,region,error,cap if cap is not None else "",float(active),len(linked),
                                 len(midpoint),int(linked==midpoint),np.max(high-low),np.mean((high-low)[:,2,2])))
            plans.append((region,error,cap,{"pressure-only":[],"complete":linked,"unlinked-midpoint":midpoint}))
        locked.append((family,name,plans))
    (out/filename(replicate,"lock.json")).write_text(json.dumps(locked,separators=(",",":"))+"\n")
    write_rows(out/filename(replicate,"calibration.csv"),
               "family section setting pressure_error cap_over_r active_fraction complete_meters unlinked_meters "
               "same_layout max_pair_width mean_pair_width",measurements)


def decode(envelope,p_read,flow_read,error,union,cap,truth):
    p0,p1 = bounds(p_read,error,"relative",union)
    done = gate(p0,p1,cap)
    if envelope is None:
        labels = np.broadcast_to(done[:,None],truth.shape)
    else:
        elo,ehi = envelope.energy(*bounds(flow_read,FLOW_ERROR,"relative",union))
        labels = verdict(*pressure_limits(p0[:,None],p1[:,None],elo,ehi),cap[:,None])
        assert np.all((done[:,None]==0)|(labels==done[:,None]))
    assert np.all((labels==0)|(labels==truth))
    return done,np.count_nonzero(labels,axis=1)


def price(groups,p,flow,error,caps,truth):
    envelope = PairEnvelope(M,groups) if groups else None
    readings = np.column_stack([flow[:,g].sum(axis=1) for g in groups]) if groups else flow[:,:0]
    done,certified = decode(envelope,p,readings,error,True,caps,truth)
    upper = len(groups)*(done==0)+1.5*(M-1-certified)
    reports = (1-error,1.,1+error) if error else (1.,)
    grade = []
    for s,t in product(reports,(1-FLOW_ERROR,1.,1+FLOW_ERROR) if groups else (1.,)):
        acted,count = decode(envelope,s*p,t*readings,error,False,caps,truth)
        grade.append(len(groups)*(acted==0)+1.5*(M-1-count))
    lower = np.max(grade,axis=0)
    assert np.all(lower<=upper+1e-12)
    assert np.all(certified[done!=0]==M-1)
    return done,certified,lower,upper


def evaluate(archive,out,replicate):
    lock_rows = json.loads((out/filename(replicate,"lock.json")).read_text())
    pressure,service = [],[]
    for data,frozen in zip(sections(archive,replicate),lock_rows,strict=True):
        family,name,make_net = data
        assert [family,name]==frozen[:2]
        for split,schedule in SETS.items():
            if replicate and split != "three-open":
                continue
            p,q,r,refs,_,_ = reference_panel(make_net,schedule)
            tags = [(family,name,split,"-".join(map(str,b))) for b in schedule]
            pressure.extend((*tag,j,p[i],r[i],*refs[i,j]) for i,tag in enumerate(tags) for j in range(M-1))
            for region,error,declared,policies in frozen[-1]:
                target = caps_for(region,declared,p/r)
                signs = np.where(refs<=target[:,None,None]*r[:,None,None],1,-1)
                assert np.array_equal(signs[:,:,0],signs[:,:,1])
                cache = {}
                for key,layout in policies.items():
                    groups = tuple(map(tuple,layout))
                    if groups not in cache:
                        cache[groups] = price(groups,p/r,q,error,target,signs[:,:,0])
                    d,c,low,high = cache[groups]
                    for tag,g,k,a,b in zip(tags,d,c,low,high,strict=True):
                        service.append((*tag,region,error,key,len(groups),g,k,a,b))
    write_rows(out/filename(replicate,"pressure.csv"),
               "family section split banks target p_nominal resistance fixed_head fixed_flux",pressure)
    write_rows(out/filename(replicate,"service.csv"),
               "family section split banks setting pressure_error rule installed gate guaranteed cost_lower cost_upper",service)
    summary = defaultdict(lambda:np.zeros(5))
    for f,n,split,b,region,e,rule,meters,done,k,lo,hi in service:
        summary[f,split,region,e,rule] += [1,done!=0,k,lo,hi]
    write_rows(out/filename(replicate,"cost.csv"),
               "family split setting pressure_error rule states pressure_gated guaranteed cost_lower cost_upper",
               [(*key,*x) for key,x in sorted(summary.items())])


def diagnose(archive,out,replicate):
    plans = json.loads((out/filename(replicate,"lock.json")).read_text())
    observed = defaultdict(float)
    with (out/filename(replicate,"service.csv")).open() as stream:
        for row in csv.DictReader(stream):
            if row["family"]=="SPE10" and row["split"]=="three-open" and row["setting"]=="absolute50":
                key = row["section"],float(row["pressure_error"]),row["rule"]
                observed[key] += float(row["cost_upper"])
    rows = []
    for data, frozen in zip(sections(archive,replicate),plans,strict=True):
        family,name,make_net = data
        if family!="SPE10":
            continue
        assert [family,name]==frozen[:2]
        r = make_net(TRAIN[0])[-1]
        commissioning, holdout = [tuple(map(np.array,zip(*(flow(make_net(b)) for b in plan),strict=True)))
                                 for plan in (TRAIN,TEST)]
        for setting,error,cap,policies in frozen[-1]:
            if setting!="absolute50":
                continue
            complete,mid = [tuple(map(tuple,policies[r])) for r in ("complete","unlinked-midpoint")]
            diagnostics = []
            for p,q in (commissioning,holdout):
                full,_,_,done = local_intervals(p/r,q,np.full(len(p),cap),error)
                def cost(layout):
                    return len(layout)*np.mean(done==0) - placement_value(full,layout,0)/2
                diagnostics.append(len(p)*(cost(mid)-cost(complete)))
            high = observed[name,error,"unlinked-midpoint"]-observed[name,error,"complete"]
            assert diagnostics[0] >= -1e-10
            rows.append((family,name,error,*diagnostics,high))
    write_rows(out/filename(replicate,"diagnostic.csv"),
               "family section pressure_error commissioning_local new_local new_conservation",rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("lock","grade","diagnose"))
    p.add_argument("archive",type=Path)
    p.add_argument("--output",type=Path,default=ROOT)
    p.add_argument("--replicate", action="store_true")
    args=p.parse_args()
    {"lock":lock,"grade":evaluate,"diagnose":diagnose}[args.mode](args.archive,args.output,args.replicate)
