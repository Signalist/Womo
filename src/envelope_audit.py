"""Certify bounded correction value using public forecast-disagreement limits."""
import argparse
from fractions import Fraction
import json
from math import ceil,log
from pathlib import Path

import numpy as np

from native_paid_bounds import archive_windows, replay_rank
from native_swap_audit import CONFIG, DOMAINS, field_forecasts, field_rank, velocity
from severity_audit import kl_upper
from sparse_purchase import allocation_orders

RESULTS = Path("results/icml")
SCALE = CONFIG/"envelope_scales.json"
ALPHA = Fraction(1,60)


def observable_bound(issued, visible, seen, winner):
    chosen = issued[np.arange(len(winner)),:,winner]
    visible_loss = abs(visible-chosen[:,seen])[:,:,None]-abs(visible[:,:,None]-issued[:,seen])
    unseen_bound = abs(chosen[:,~seen,None]-issued[:,~seen])
    return np.maximum(0.,(visible_loss.sum(1)+unseen_bound.sum(1)).max(1)/issued.shape[1])


def completed_gain(issued,target,winner):
    losses = abs(issued-target[:,:,None]).mean(1)
    return np.maximum(0.,losses[np.arange(len(winner)),winner]-losses.min(1))


def weather_case(issued, anchor, target, transform):
    margin,winner = replay_rank(issued,anchor,target,transform)
    visible = np.arange(18)<12
    return margin,np.column_stack((observable_bound(issued,target[:,visible],visible,winner),
                                   completed_gain(issued,target,winner)))


def field_case(raw):
    issued,target = field_forecasts(raw)
    margin,winner = field_rank(issued,target)
    seen = np.zeros((8,8,2),dtype=bool)
    seen[1::4,1::4] = True
    seen = seen.ravel()
    issued = issued.reshape(len(winner),-1,3)
    target = target.reshape(len(winner),-1)
    return np.column_stack((margin,observable_bound(issued,target[:,seen],seen,winner),
                            completed_gain(issued,target,winner)))


def inputs(calibration):
    tag,year = ("sparse",2022) if calibration else ("envelope",2015)
    rows = json.loads((CONFIG/f"{tag}_weather.json").read_text())
    meta,margin,values = archive_windows(rows,year,weather_case)
    yield "weather",np.column_stack((margin,values)),sum(bool(x.get("windows")) for x in meta)
    fields = json.loads((CONFIG/f"{tag}_fields.json").read_text())
    for name in DOMAINS[1:]:
        cases = [r for r in fields if r["dataset"]==name]
        assert len(cases)==4
        yield name,np.concatenate([field_case(velocity(r)) for r in cases]),4


def fit():
    divisors = {name:float(np.quantile(values[values[:,1]>0,1],.95))
                for name,values,_ in inputs(True)}
    payload = json.dumps(divisors,indent=2,allow_nan=False)+"\n"
    if SCALE.exists():
        assert SCALE.read_text()==payload
    SCALE.write_text(payload)
    print(divisors,flush=True)


def top(values,b):
    return float(np.partition(values,len(values)-b)[-b:].sum())


def reserve(b,total_cap,pilot,alpha=ALPHA):
    gamma = total_cap/b
    return min(b//4,max(1,ceil(b*(gamma*log(1/float(alpha))/(1+pilot))**(1/3))))


def run_policy(values,scale,seed):
    count = len(values)//4*4
    b = count//4
    margin,bound,gain = values[:count].T
    cap = np.minimum(1.,bound/scale)
    y = np.minimum(1.,gain/scale)
    np.testing.assert_array_less(y-cap,1e-11)
    ranks = np.argsort(margin,kind="stable")
    proposal = ranks[:b]
    order,lottery = allocation_orders(proposal,count,np.random.default_rng(seed))
    pilot = float(y[order[:b-b//4]].sum())
    audit_size = reserve(b,float(cap.sum()),pilot)
    core = order[:b-audit_size]
    unread = np.ones(count,bool)
    unread[core] = False
    pool = np.flatnonzero(unread)
    core_mass = float(y[core].sum())
    envelope_mass = float(cap[pool].sum())
    true_oracle = top(y,b)
    directed = float(y[proposal].sum())

    def summarize(paid,upper_mass=None):
        assert len(paid)==len(np.unique(paid))==b
        values = cap.copy()
        values[paid] = y[paid]
        deterministic = top(values,b)
        upper = deterministic if upper_mass is None else min(deterministic,upper_mass)
        obtained = float(y[paid].sum())
        return dict(obtained=obtained,oracle_fraction=obtained/true_oracle if true_oracle else 1.,
                    retention=obtained/directed if directed else None,
                    certificate=obtained/upper if upper else 1.,
                    deterministic_upper=deterministic,oracle_upper=upper,kl_mass_upper=upper_mass)

    # Matched core and reserve, with uniform audit and both forms of its endpoint.
    uniform_draw = lottery[unread[lottery]][:audit_size]
    uniform = np.r_[core,uniform_draw]
    uniform_upper = min(b,core_mass+len(pool)*kl_upper(float(y[uniform_draw].mean()),audit_size,ALPHA))
    std = summarize(uniform,uniform_upper)
    std["certificate_without_envelopes"] = std["obtained"]/uniform_upper

    if envelope_mass>0:
        rng = np.random.default_rng(seed+100)
        drawn = rng.choice(pool,audit_size,replace=True,p=cap[pool]/envelope_mass)
        normalized = float((y[drawn]/cap[drawn]).mean())
        sum_upper = min(b,core_mass+envelope_mass*kl_upper(normalized,audit_size,ALPHA))
    else:
        drawn = np.empty(0,int)
        sum_upper = core_mass
    sample = np.unique(drawn)
    fill = unread.copy()
    fill[sample] = False
    paid = np.r_[core,sample,ranks[fill[ranks]][:audit_size-len(sample)]]
    weighted = summarize(paid,sum_upper)
    assert true_oracle<=b
    record = dict(windows=count,budget=b,oracle=true_oracle,cap_scale=scale,pilot_gain=pilot,reserve=audit_size,
                  tail_envelope_mass=envelope_mass,envelope_fraction=envelope_mass/len(pool),
                  duplicate_draws=len(drawn)-len(sample),uniform=std,envelope=weighted,
                  direct=summarize(proposal),
                  passes=weighted["certificate"]>=.5 and weighted["retention"]>=.9,
                  observed_covers=weighted["oracle_upper"]+1e-11>=true_oracle)
    multiplicities = np.bincount(drawn,minlength=count)
    ledger = np.column_stack((margin,bound,gain,cap,y,np.isin(np.arange(count),core),
                               multiplicities,np.isin(np.arange(count),paid),np.isin(np.arange(count),uniform)))
    return record,ledger


def evaluate():
    scales = json.loads(SCALE.read_text())
    result = {}
    for index,(name,values,groups) in enumerate(inputs(False)):
        record,ledger = run_policy(values,scales[name],907410+index)
        result[name] = dict(**record,eligible_groups=groups)
        np.savetxt(RESULTS/f"envelope_{name}_windows.csv",ledger,
                   fmt=["%.17g"]*5+["%d"]*4,delimiter=",",
                   header="margin,bound,gain,cap,utility,core,draw_count,envelope_paid,uniform_paid",comments="")
    (RESULTS/"envelope_audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("fit","test"))
    args = parser.parse_args()
    if args.action=="fit":
        fit()
    else:
        evaluate()
