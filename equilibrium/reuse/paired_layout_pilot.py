"""Compare previously proposed layouts with a basis of temporary meter reports."""

import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from absolute_headroom import FLOW_ERROR, gate, pressure_limits, price, sections, verdict
from precision_placement import reference_panel
from saigup_inlet import ROOT, fixed_head
from saigup_layout_transfer import flow, write_rows
from saigup_meter_error import PairEnvelope
from sparse_regret_selection import enumerate_layouts
from spe10_commission import M, TRAIN

FOUR = sorted(combinations(range(8),4),key=lambda b: sha256(
    ("paired-pilot-20261205:"+"".join(map(str,b))).encode()).hexdigest())
PILOTS, SERVICE = FOUR[:8],FOUR[8:32]
HORIZONS = (1,5,20)
METHODS = ("fixed-complete","fixed-unlinked","basis-priority","basis-first","union-priority",
           "full-priority","noisy-negative","noisy-positive")


def joint_rows(m, groups):
    matrix = np.zeros((len(groups),m))
    for k,g in enumerate(groups):
        matrix[k,list(g)] = 1.
    return matrix


def needed(m, groups):
    """Rank of requested sums modulo the known unit-flow total."""
    pairs = {g[0] for g in groups if len(g)==2}
    measured = {g[0] for g in groups if len(g)==1}
    start,pins,odd_free = 0,0,False
    for end in range(1,m+1):
        if end-1 in pairs:
            continue
        fixed = any(j in measured for j in range(start,end))
        pins += fixed
        odd_free |= not fixed and (end-start)%2==1
        start = end
    return len(pairs)+pins-int(not odd_free)


def basis(m, groups):
    union = joint_rows(m,groups)
    rows = np.ones((1,m))
    keep = []
    for j, row in enumerate(union):
        candidate = np.row_stack((rows,row))
        if np.linalg.matrix_rank(candidate)>len(rows):
            rows = candidate
            keep.append(j)
    assert len(keep)==needed(m,groups)
    reconstruction = np.linalg.solve(rows @ rows.T,rows @ union.T).T
    # With path incidence and the total row the coefficients are integral.
    integer = np.rint(reconstruction)
    np.testing.assert_allclose(reconstruction,integer,atol=1e-10,rtol=0.)
    np.testing.assert_array_equal(integer @ rows,union)
    return keep,integer


def check_bases():
    checked=0
    for m in (3,4,5):
        for left,right in combinations(enumerate_layouts(m,2),2):
            groups = tuple(sorted(set(left)|set(right)))
            basis(m,groups)
            checked+=1
    assert checked>250


def frozen(archive):
    for flag,cohort in ((False,"primary"),(True,"replication")):
        pre = "replication-" if flag else ""
        saved = json.loads((ROOT/f"absolute-headroom-{pre}lock.json").read_text())
        for (family,name,make_net),item in zip(sections(archive,flag),saved,strict=True):
            assert [family,name]==item[:2]
            fixed = next((c,p) for tag,e,c,p in item[2] if tag=="absolute50" and e==0.)
            cap, policies = fixed
            lhs,rhs = [tuple(map(tuple,policies[k])) for k in ("complete","unlinked-midpoint")]
            yield cohort,family,name,make_net,float(cap),(lhs,rhs)


def predicted_cost(groups,lower,upper,p,cap):
    if not groups:
        return 1.5*(M-1)
    t = (1+FLOW_ERROR)/(1-FLOW_ERROR)
    e0,e1 = PairEnvelope(M,groups).energy(lower[None,:]/t,upper[None,:]*t)
    label = verdict(*pressure_limits(p,p,e0,e1),cap)
    return len(groups)+1.5*(M-1-np.count_nonzero(label))


def estimate(sums,coeff,error):
    high,low = sums/(1-error),sums/(1+error)
    upper = np.maximum(coeff[:,1:]*low,coeff[:,1:]*high).sum(axis=1)+coeff[:,0]
    lower = np.minimum(coeff[:,1:]*low,coeff[:,1:]*high).sum(axis=1)+coeff[:,0]
    return np.maximum(0.,lower),np.minimum(1.,upper)


def compare(archive,out):
    check_bases()
    installed, details, setup = [],[],[]
    for cohort,family,name,make_net,cap,layouts in frozen(archive):
        key = cohort,family,name
        choices = {rule:(0,0,0) for rule in METHODS}
        choices["fixed-unlinked"] = (1,0,0)
        groups = tuple(sorted(set(layouts[0])|set(layouts[1])))
        if layouts[0]!=layouts[1]:
            r = make_net(TRAIN[0])[-1]
            keep,coeff = basis(M,groups)
            vectors = joint_rows(M,groups)
            ids = [np.array([groups.index(g) for g in layout],dtype=int) for layout in layouts]

            @lru_cache(None)
            def scout(i):
                a,b,g,src,_,_ = make_net(PILOTS[i])
                return fixed_head(a,b,g,src)/r

            @lru_cache(None)
            def measure(i):
                pressure,q = flow(make_net(PILOTS[i]))
                p = scout(i)
                np.testing.assert_allclose(p,pressure/r,rtol=2e-8,atol=0.)
                truth = vectors@q
                return p,vectors[keep]@q,truth

            active = [i for i in range(8) if gate(scout(i),scout(i),cap)==0]
            chosen = sorted(active,key=lambda i:(abs(cap-scout(i)-2/M**2),i))[:3]
            first = active[:3]
            first_charge = first[-1]+1 if len(first)==3 else 8
            for rule,sets,cost,error,sign in (
                    ("basis-priority",chosen,8,0.,0),
                    ("basis-first",first,first_charge,0.,0),
                    ("noisy-negative",chosen,8,FLOW_ERROR,-1),
                    ("noisy-positive",chosen,8,FLOW_ERROR,1)):
                sums=np.zeros(2)
                for i in sets:
                    p,raw,truth = measure(i)
                    measured=raw*(1+sign*error*(-1.)**np.arange(len(raw)))
                    low,high = estimate(measured,coeff,error)
                    np.testing.assert_array_less(low,truth+1e-12)
                    np.testing.assert_array_less(truth,high+1e-12)
                    scores=np.array([predicted_cost(layout,low[ix],high[ix],p,cap)
                                     for layout,ix in zip(layouts,ids,strict=True)])
                    if not error:
                        direct=np.array([predicted_cost(layout,truth[ix],truth[ix],p,cap)
                                         for layout,ix in zip(layouts,ids,strict=True)])
                        np.testing.assert_array_equal(scores,direct)
                    sums+=scores
                    details.append((*key,rule,"".join(map(str,PILOTS[i])),p,len(raw),*scores))
                choices[rule]=(int(np.argmin(sums)),cost,len(sets)*len(keep))
            for rule,channels in (("union-priority",len(groups)),("full-priority",M)):
                chosen_layout,cost,_=choices["basis-priority"]
                choices[rule]=(chosen_layout,cost,len(chosen)*channels)
        saved={}
        for rule,(choice,p_reads,q_reads) in choices.items():
            saved[rule]=(choice,p_reads,q_reads)
            setup.append((*key,rule,int(layouts[0]!=layouts[1]),choice,p_reads,q_reads,len(groups)))
        installed.append((*key,cap,layouts,saved))
    (out/"paired-layout-pilot-lock.json").write_text(json.dumps(installed,separators=(",",":"))+"\n")
    write_rows(out/"paired-layout-pilot-setup.csv",
               "cohort family section rule distinct choose_unlinked nominal_reads flow_reads distinct_native",setup)
    write_rows(out/"paired-layout-pilot-training.csv",
               "cohort family section rule banks p_over_r basis_reads complete_upper unlinked_upper",details)


def evaluate(archive, out):
    saved=json.loads((out/"paired-layout-pilot-lock.json").read_text())
    pressure,service=[],[]
    total=defaultdict(lambda:np.zeros(4))
    exact_section_rows=[]
    for data,row in zip(frozen(archive),saved,strict=True):
        co,f,n,make_net,cap,layouts = data
        assert [co,f,n,cap]==row[:4]
        p, q, r, refs, _, _ = reference_panel(make_net, SERVICE)
        target=np.full(len(p),cap)
        signs=np.where(refs<=target[:,None,None]*r[:,None,None],1,-1)
        assert np.array_equal(signs[:,:,0],signs[:,:,1])
        tags=[(co,f,n,"".join(map(str,b))) for b in SERVICE]
        pressure.extend((*tag,j,p[i],r[i],*refs[i,j])
                        for i,tag in enumerate(tags) for j in range(M-1))
        costs_by_layout = {
            layout: price(layout, p/r, q, 0., target, signs[:, :, 0])
            for layout in set(layouts)
        }
        oracle = min(range(2), key=lambda i: costs_by_layout[layouts[i]][3].sum())
        row[-1]["hindsight"]=(oracle,0,0)
        for rule,(choice,nominal_reads,flow_reads) in row[-1].items():
            _, cert, lo, hi = costs_by_layout[layouts[choice]]
            service.extend((*tag,rule,choice,k,l,h) for tag,k,l,h in zip(tags,cert,lo,hi,strict=True))
            total[co,f,rule] += [lo.sum(),hi.sum(),nominal_reads,flow_reads]
            exact_section_rows.append((co,f,n,rule,lo.sum(),hi.sum(),nominal_reads,flow_reads))
    write_rows(out/"paired-layout-pilot-pressure.csv",
               "cohort family section banks target nominal resistance fixed_head fixed_flux",pressure)
    write_rows(out/"paired-layout-pilot-service.csv",
               "cohort family section banks rule choose_unlinked certified cost_lower cost_upper",service)
    write_rows(out/"paired-layout-pilot-sections.csv",
               "cohort family section rule cycle_lower cycle_upper nominal_reads flow_reads",exact_section_rows)
    write_rows(out/"paired-layout-pilot-cost.csv",
               "cohort family rule cycles cycle_lower cycle_upper setup_pressure setup_flow total_lower total_upper",
               [(*k,horizon,*v,horizon*v[0]+v[2]+v[3],horizon*v[1]+v[2]+v[3])
                for k,v in sorted(total.items()) for horizon in HORIZONS])


def diagnose(archive,out):
    online=defaultdict(dict)
    with (out/"paired-layout-pilot-sections.csv").open() as stream:
        for r in csv.DictReader(stream):
            k = tuple(r[s] for s in ("cohort","family","section"))
            online[k][r["rule"]] = (float(r["cycle_lower"]),float(r["cycle_upper"]))
    rows=[]
    for co,f,n,make_net,cap,layouts in frozen(archive):
        if layouts[0]==layouts[1]:
            continue
        r=make_net(TRAIN[0])[-1]
        diff=[]
        for banks in PILOTS:
            p,q=flow(make_net(banks))
            ratio=p/r
            if gate(ratio,ratio,cap)!=0:
                continue
            values=[]
            for groups in layouts:
                true=joint_rows(M,groups)@q
                values.append(predicted_cost(groups,true,true,ratio,cap))
            diff.append(values[1]-values[0])
        options=[sum(p) for p in combinations(diff,min(3,len(diff)))]
        fixed,unlinked=(online[co,f,n][s] for s in ("fixed-complete","fixed-unlinked"))
        rows.append((co,f,n,len(diff),len(options),sum(d<0 for d in options),
                     sum(d>=0 for d in options),unlinked[0]-fixed[1],unlinked[1]-fixed[0]))
    write_rows(out/"paired-layout-pilot-diagnostic.csv",
               "cohort family section active triple_options choose_unlinked choose_complete "
               "service_diff_lower service_diff_upper",rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("lock","grade","diagnose"))
    cli.add_argument("archive",type=Path)
    cli.add_argument("--output",type=Path,default=ROOT)
    args=cli.parse_args()
    {"lock":compare,"grade":evaluate,"diagnose":diagnose}[args.mode](args.archive,args.output)
